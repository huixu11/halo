"""Turn resolved Open-SWE-Traces trajectories (nvidia/Open-SWE-Traces, CC BY 4.0) into SFT rows for general agent
training before SparkPilot: each row is the task's head, a window of the turns before one sampled assistant turn, and
that turn, so a trajectory far past the training length still trains, one turn per row, as the SparkPilot SFT rows do.
Train with ``train_on_last_assistant_only: true``.

    python scripts/environments/sparkpilot/open_swe_traces.py --out open_swe_sft.jsonl --max_trajectories 1000
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download

REPO = "nvidia/Open-SWE-Traces"
_COLUMNS = ["trajectory_id", "messages", "tools", "resolved"]
_TRUNCATION_NOTE = "\n[... {} characters cut]"


def _size(message: dict[str, Any]) -> int:
    return len(json.dumps(message))


def _message(raw: dict[str, Any], *, reasoning: bool, max_tool_chars: int) -> dict[str, Any]:
    """``raw`` in the chat format the SFT rows use: an assistant turn's calls as OpenAI calls, its reasoning only when
    ``reasoning`` (history renders without it), and a tool result cut to ``max_tool_chars``."""
    message = {"role": raw["role"], "content": raw.get("content") or ""}
    if raw["role"] == "assistant":
        if raw.get("tool_calls"):
            message["tool_calls"] = [
                {
                    "id": call.get("id"),
                    "type": "function",
                    "function": {"name": call["function"]["name"], "arguments": call["function"]["arguments"]},
                }
                for call in raw["tool_calls"]
            ]
        if reasoning and raw.get("reasoning_content"):
            message["reasoning_content"] = raw["reasoning_content"]
    elif raw["role"] == "tool" and len(message["content"]) > max_tool_chars:
        cut = len(message["content"]) - max_tool_chars
        message["content"] = message["content"][:max_tool_chars] + _TRUNCATION_NOTE.format(cut)
    return message


def window_rows(
    messages: Sequence[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    turns: int,
    max_chars: int,
    max_tool_chars: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Up to ``turns`` SFT rows of one trajectory, one per sampled assistant turn: the messages before the first
    assistant turn (system and task), then as many of the turns before the sampled one as fit ``max_chars`` of JSON,
    starting at an assistant turn so no tool result lacks its call, then the sampled turn with its reasoning. A turn
    whose head and own text alone overrun ``max_chars`` yields no row."""
    first = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), None)
    if first is None:
        return []
    head = [_message(m, reasoning=False, max_tool_chars=max_tool_chars) for m in messages[:first]]
    assistant_turns = [i for i in range(first, len(messages)) if messages[i]["role"] == "assistant"]
    rows = []
    for i in sorted(rng.sample(assistant_turns, min(turns, len(assistant_turns)))):
        target = _message(messages[i], reasoning=True, max_tool_chars=max_tool_chars)
        budget = max_chars - sum(map(_size, head)) - _size(target)
        if budget < 0:
            continue
        window: list[dict[str, Any]] = []
        for raw in reversed(messages[first:i]):
            message = _message(raw, reasoning=False, max_tool_chars=max_tool_chars)
            if _size(message) > budget:
                break
            window.insert(0, message)
            budget -= _size(message)
        while window and window[0]["role"] != "assistant":
            window.pop(0)
        rows.append({"messages": [*head, *window, target], "tools": tools})
    return rows


def _trajectories(files: Sequence[Path], limit: int) -> Iterator[dict[str, Any]]:
    """The resolved trajectories of ``files``, in order, at most ``limit``."""
    taken = 0
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=_COLUMNS):
            for row in batch.to_pylist():
                if row["resolved"] != 1:
                    continue
                yield row
                taken += 1
                if taken >= limit:
                    return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="SFT rows (JSONL); <out>.meta.json records the source")
    parser.add_argument(
        "--harness", default="openhands", help="Agent harness folder under data/ (default: %(default)s)"
    )
    parser.add_argument(
        "--generator",
        default="qwen38_flash_next",
        help="Generating model folder under the harness (default: %(default)s)",
    )
    parser.add_argument("--revision", default="main", help="Dataset revision (default: %(default)s)")
    parser.add_argument("--max_trajectories", type=int, default=1000, help="Resolved trajectories to take")
    parser.add_argument("--turns_per_trajectory", type=int, default=2, help="Assistant turns sampled per trajectory")
    parser.add_argument(
        "--max_chars", type=int, default=48000, help="Row size in characters of JSON, about 12k tokens by default"
    )
    parser.add_argument("--max_tool_chars", type=int, default=4000, help="Characters kept of each tool result")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the file order, which decides the trajectories taken, and of the turns sampled per trajectory",
    )
    args = parser.parse_args()
    if os.path.exists(args.out):
        parser.error(f"--out {args.out} exists: name a new file")

    sha = HfApi().dataset_info(REPO, revision=args.revision).sha
    pattern = f"data/{args.harness}/{args.generator}/**/*.parquet"
    local = Path(snapshot_download(REPO, repo_type="dataset", revision=sha, allow_patterns=[pattern]))
    files = sorted(local.glob(pattern))
    if not files:
        parser.error(f"{REPO}@{sha} holds no file under data/{args.harness}/{args.generator}/")
    rng = random.Random(args.seed)
    rng.shuffle(files)
    trajectories = rows = 0
    with open(args.out, "w") as f:
        for trajectory in _trajectories(files, args.max_trajectories):
            tools = [json.loads(tool) for tool in trajectory["tools"]]
            turn_rng = random.Random(f"{args.seed}:{trajectory['trajectory_id']}")
            for row in window_rows(
                trajectory["messages"],
                tools,
                turns=args.turns_per_trajectory,
                max_chars=args.max_chars,
                max_tool_chars=args.max_tool_chars,
                rng=turn_rng,
            ):
                f.write(json.dumps(row) + "\n")
                rows += 1
            trajectories += 1
    meta = {"source": REPO, "revision": sha, "pattern": pattern, "trajectories": trajectories, "rows": rows}
    meta |= {key: getattr(args, key) for key in ("turns_per_trajectory", "max_chars", "max_tool_chars", "seed")}
    with open(args.out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
