"""Collect SparkPilot episodes into offline GRPO rows, for models where Halo refuses online and async GRPO
(Nemotron-H: agent-docs/models/nemotron-h.md#rl-weight-sync).

Offline GRPO supervises every completion token, so a whole multi-turn episode cannot be one completion: the model
would be trained to write the Spark tool outputs. Each row is instead one decision point:

- ``prompt``: the conversation up to turn t, as the environment showed it to the engine;
- ``completions``: ``group_size`` sampled next assistant turns (a tool call, or the final answer), one message each;
- ``rewards``: each candidate's episode reward, from a rollout continued after it with the same policy and graded
  by the environment (``sparkpilot_score`` plus any shaping configured on it).

Turn t branches off a trunk: the first candidate of every earlier turn, so the states are ones the policy reaches.
A branch replays the trunk into a fresh episode; the replay backend is deterministic per ``replay_seed``, so it
reaches the same state. Candidates the engine cut (length, abort) are dropped, since a cut turn must not train as a
stop, and so are branches graded invalid (a Spark service error); a group needs two candidates left.

    python -m halo.environments.tasks.sparkpilot_service.offline --base-url http://localhost:8000/v1 \\
        --model <served name> --out sparkpilot_offline_grpo.jsonl

Train the output with ``scripts/training/grpo/offline.py`` and ``tools_field: tools``.

``--sft-out`` also writes SFT rows from the branches whose episode scored at least ``--sft-min-reward`` (default
0.5: the last rerun was correct), for a model that has to learn the tool calls first, such as a Base release. Each
row is one trainable assistant turn after the conversation before it, as the engine saw it; train with
``train_on_last_assistant_only: true``, so the loss covers that turn and the rows match what the policy is sampled
on. A row repeated across branches is written once.
"""

import argparse
import asyncio
import json
import os
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY
from halo.environments.episodes.messages import EnvStep
from halo.environments.tasks.sparkpilot import SparkPilotEnvironment
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

from .client import EVAL_PATH, TRAIN_PATH, build_environment

# Keys a chat-completions request carries per message; the environment's observation may hold more.
_REQUEST_MESSAGE_KEYS = ("role", "content", "name", "tool_calls", "tool_call_id", "reasoning_content")


@dataclass(frozen=True)
class Turn:
    """One sampled assistant turn: ``tool_calls`` in OpenAI format, ``reasoning`` from the engine's parser."""

    content: str
    tool_calls: tuple[dict[str, Any], ...] = ()
    reasoning: str | None = None
    finish_reason: str = "stop"

    @property
    def cut(self) -> bool:
        return self.finish_reason in ENGINE_CUT_FINISH_REASONS

    def step_context(self) -> dict[str, Any]:
        """The ``context`` the environment's ``step_async`` reads for this action."""
        return {"tool_calls": list(self.tool_calls), "reasoning": self.reasoning, "finish_reason": self.finish_reason}


# (messages, tools, n) -> n sampled turns.
Policy = Callable[[list[dict[str, Any]], list[dict[str, Any]], int], Awaitable[list[Turn]]]


def openai_policy(
    base_url: str,
    model: str,
    *,
    api_key: str = "EMPTY",
    temperature: float = 1.0,
    max_tokens: int = 4096,
    extra_body: dict[str, Any] | None = None,
) -> Policy:
    """A policy served behind an OpenAI-compatible endpoint (vLLM or SGLang with a tool-call parser)."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    async def sample(messages: list[dict[str, Any]], tools: list[dict[str, Any]], n: int) -> list[Turn]:
        response = await client.chat.completions.create(
            model=model,
            messages=[_request_message(m) for m in messages],
            tools=tools,
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        return [_turn_from_choice(choice) for choice in response.choices]

    return sample


def _request_message(message: dict[str, Any]) -> dict[str, Any]:
    out = {k: message[k] for k in _REQUEST_MESSAGE_KEYS if message.get(k) is not None}
    if "thinking" in message and "reasoning_content" not in out and message["thinking"]:
        out["reasoning_content"] = message["thinking"]
    return out


def _turn_from_choice(choice: Any) -> Turn:
    message = choice.message
    extra = getattr(message, "model_extra", None) or {}
    reasoning = extra.get("reasoning_content") or extra.get("reasoning")
    tool_calls = tuple(
        {
            "id": tc.id,
            "type": "function",
            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
        }
        for tc in message.tool_calls or ()
    )
    return Turn(
        content=message.content or "",
        tool_calls=tool_calls,
        reasoning=reasoning or None,
        finish_reason=choice.finish_reason or "stop",
    )


def require_distinct_job_ids(rows: Sequence[dict[str, Any]]) -> None:
    """A run resumes by ``spark_job_id``, so two rows sharing one would be taken for each other."""
    seen, repeated = set(), set()
    for row in rows:
        (repeated if row["spark_job_id"] in seen else seen).add(row["spark_job_id"])
    if repeated:
        raise ValueError(f"dataset rows must have distinct spark_job_id values; repeated: {sorted(repeated)[:5]}")


def _context(row: dict[str, Any]) -> dict[str, Any]:
    return {"spark_job_id": row["spark_job_id"]}


async def _replay(env: SparkPilotEnvironment, row: dict[str, Any], actions: Sequence[Turn]) -> tuple[int, EnvStep]:
    """A fresh episode with ``actions`` stepped in; the replay backend makes it reach the same state each time."""
    (episode_id,), (step,) = await env.reset_async([row["prompt"]], [_context(row)])
    for action in actions:
        if step.done:
            break
        (step,) = await env.step_async([episode_id], [action.content], [action.step_context()])
    return episode_id, step


def _turn_rows(env: SparkPilotEnvironment, messages: Sequence[Any]) -> list[list[dict[str, Any]]]:
    """One message list per trainable assistant turn: the conversation before it as the engine saw it, then the turn
    with its reasoning."""
    return [
        [m.to_dict(include_thinking=True) for m in env.observation_view(messages[:i])]
        + [message.to_dict(include_thinking=True)]
        for i, message in enumerate(messages)
        if message.role == "assistant" and not message.untrainable
    ]


def sft_rows(
    episodes: Sequence[tuple[float, list[list[dict[str, Any]]]]],
    tools: list[dict[str, Any]],
    *,
    min_reward: float = 0.5,
) -> list[dict[str, Any]]:
    """The SFT rows of the episodes scoring at least ``min_reward``, each distinct row once."""
    seen, rows = set(), []
    for reward, turn_rows in episodes:
        if reward < min_reward:
            continue
        for messages in turn_rows:
            key = json.dumps(messages, sort_keys=True)
            if key not in seen:
                seen.add(key)
                rows.append({"messages": messages, "tools": tools})
    return rows


async def _branch(
    env: SparkPilotEnvironment,
    row: dict[str, Any],
    policy: Policy,
    tools: list[dict[str, Any]],
    trunk: Sequence[Turn],
    candidate: Turn,
    turn_index: int,
    episodes: list[tuple[float, list[dict[str, Any]]]] | None = None,
) -> tuple[dict[str, Any], float] | None:
    """The candidate's message as the environment recorded it, and the reward of the episode continued after it;
    ``None`` for an episode graded invalid. Appends the episode's SFT rows and reward to ``episodes``."""
    episode_id, step = await _replay(env, row, [*trunk, candidate])
    try:
        message = step.trajectory.messages[turn_index].to_dict(include_thinking=True)
        while not step.done:
            (turn,) = await policy(step.observation, tools, 1)
            (step,) = await env.step_async([episode_id], [turn.content], [turn.step_context()])
        if step.info.get(EPISODE_INVALID_KEY):
            return None
        if episodes is not None:
            episodes.append((step.trajectory.total_reward, _turn_rows(env, step.trajectory.messages)))
        return message, step.trajectory.total_reward
    finally:
        env.cleanup([episode_id])


async def collect_task(
    env: SparkPilotEnvironment,
    row: dict[str, Any],
    policy: Policy,
    *,
    group_size: int = 8,
    branch_turns: int = 4,
    episodes: list[tuple[float, list[list[dict[str, Any]]]]] | None = None,
) -> list[dict[str, Any]]:
    """The offline GRPO rows of one dataset row: one per branched turn, at most ``branch_turns``. Every scored
    branch's reward and SFT rows are appended to ``episodes``."""
    tools = env.get_tools_schema()
    trunk: list[Turn] = []
    rows = []
    for turn in range(branch_turns):
        episode_id, step = await _replay(env, row, trunk)
        env.cleanup([episode_id])
        if step.done:
            break
        prompt = step.observation
        candidates = [c for c in await policy(prompt, tools, group_size) if not c.cut]
        if not candidates:
            break
        branches = await asyncio.gather(
            *(_branch(env, row, policy, tools, trunk, c, len(prompt), episodes) for c in candidates)
        )
        scored = [b for b in branches if b is not None]
        if len(scored) >= 2:
            rows.append(
                {
                    "prompt": prompt,
                    "completions": [[message] for message, _ in scored],
                    "rewards": [reward for _, reward in scored],
                    "tools": tools,
                    "spark_job_id": row["spark_job_id"],
                    "turn": turn,
                }
            )
        trunk.append(candidates[0])
    return rows


async def collect(
    rows: Sequence[dict[str, Any]],
    policy: Policy,
    out_path: str,
    *,
    env: SparkPilotEnvironment | None = None,
    group_size: int = 8,
    branch_turns: int = 4,
    concurrency: int = 16,
    sft_out_path: str | None = None,
    sft_min_reward: float = 0.5,
) -> int:
    """Append the offline GRPO rows of ``rows`` to ``out_path`` (and SFT rows to ``sft_out_path``), skipping the
    dataset rows ``<out_path>.done`` lists; returns the number of offline GRPO rows written."""
    require_distinct_job_ids(rows)
    done_path = out_path + ".done"
    done = set()
    if os.path.exists(done_path):
        with open(done_path) as f:
            done = {line.strip() for line in f if line.strip()}
    todo = [row for row in rows if row["spark_job_id"] not in done]
    env = env or build_environment()
    semaphore = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    written = 0

    async def one(row: dict[str, Any]) -> None:
        nonlocal written
        episodes: list[tuple[float, list[list[dict[str, Any]]]]] = []
        async with semaphore:
            groups = await collect_task(
                env, row, policy, group_size=group_size, branch_turns=branch_turns, episodes=episodes
            )
        sft = sft_rows(episodes, env.get_tools_schema(), min_reward=sft_min_reward) if sft_out_path else []
        async with lock:
            with open(out_path, "a") as f:
                for group in groups:
                    f.write(json.dumps(group) + "\n")
            if sft_out_path:
                with open(sft_out_path, "a") as f:
                    for sft_row in sft:
                        f.write(json.dumps(sft_row) + "\n")
            with open(done_path, "a") as f:
                f.write(row["spark_job_id"] + "\n")
            written += len(groups)
            print(f"{row['spark_job_id']}: {len(groups)} groups, {len(sft)} SFT rows", flush=True)

    await asyncio.gather(*(one(row) for row in todo))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint serving the policy")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument(
        "--dataset", default=TRAIN_PATH, help=f"SparkPilot dataset (default: train; eval: {EVAL_PATH})"
    )
    parser.add_argument("--out", required=True, help="Offline GRPO rows; <out>.done lists the dataset rows collected")
    parser.add_argument("--sft-out", default=None, help="Also write SFT rows from well-scored episodes here")
    parser.add_argument("--sft-min-reward", type=float, default=0.5, help="Lowest episode reward for --sft-out")
    parser.add_argument("--group-size", type=int, default=8, help="Candidates per decision point (at least 2)")
    parser.add_argument("--branch-turns", type=int, default=4, help="Decision points per dataset row")
    parser.add_argument("--concurrency", type=int, default=16, help="Dataset rows collected at once")
    parser.add_argument("--limit", type=int, default=None, help="Collect a random sample of this many rows")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--env-kwargs", type=json.loads, default={}, help='JSON for build_environment, e.g. {"max_turns": 12}'
    )
    args = parser.parse_args()
    if args.group_size < 2:
        parser.error("--group-size must be at least 2: one candidate has no group to compare against")

    with open(args.dataset) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit is not None:
        rows = random.Random(args.seed).sample(rows, min(args.limit, len(rows)))
    policy = openai_policy(
        args.base_url, args.model, api_key=args.api_key, temperature=args.temperature, max_tokens=args.max_tokens
    )
    written = asyncio.run(
        collect(
            rows,
            policy,
            args.out,
            env=build_environment(**args.env_kwargs),
            group_size=args.group_size,
            branch_turns=args.branch_turns,
            concurrency=args.concurrency,
            sft_out_path=args.sft_out,
            sft_min_reward=args.sft_min_reward,
        )
    )
    print(f"wrote {written} rows to {args.out}")


if __name__ == "__main__":
    main()
