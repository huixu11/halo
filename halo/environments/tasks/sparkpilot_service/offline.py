"""Collect SparkPilot episodes into offline GRPO rows, one per decision point (the conversation so far, sampled next
turns, each one's continued episode reward), and SFT rows from the well-graded episodes, for models where Halo refuses
online GRPO (Nemotron-H). The row format, branching, filters and resume are described in
agent-docs/training-methods/async-grpo/environments/tasks/sparkpilot.md#models-without-online-rl-nemotron-h.
"""

import argparse
import asyncio
import json
import os
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from openai import APIStatusError, APITimeoutError, AsyncOpenAI

from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_INVALID_KEY
from halo.environments.episodes.messages import EnvStep, Trajectory
from halo.environments.rollouts.episode_loop import is_context_overflow
from halo.environments.tasks.sparkpilot import SPARK_OUTCOME_KEY, SparkPilotEnvironment, sparkpilot_score
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

from .client import EVAL_PATH, TRAIN_PATH, build_environment

# Keys a chat-completions request carries per message; the environment's observation may hold more.
_REQUEST_MESSAGE_KEYS = ("role", "content", "name", "tool_calls", "tool_call_id", "reasoning_content")
# Sampled turns with no parsed tool call before the server's tool parser is judged unable to read the model's calls.
UNPARSED_TURN_LIMIT = 64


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
    request_timeout: float = 300.0,
    extra_body: dict[str, Any] | None = None,
) -> Policy:
    """A policy served behind an OpenAI-compatible endpoint (vLLM or SGLang with a tool-call parser). A request that
    gets no answer in ``request_timeout`` seconds is sent once more, then raises ``APITimeoutError``."""
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=request_timeout, max_retries=1)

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


def is_request_fault(exc: BaseException) -> bool:
    """A request the episode's own length broke: a timeout, or a prompt past the served context."""
    return isinstance(exc, APITimeoutError) or (
        isinstance(exc, APIStatusError) and is_context_overflow(exc.status_code, exc.message)
    )


def watch_tool_parser(policy: Policy, limit: int = UNPARSED_TURN_LIMIT) -> Policy:
    """``policy``, raising once ``limit`` sampled turns hold no parsed tool call. SparkPilot cannot be solved without a
    call, so this means the server's tool parser does not read the model's format (or the model makes none): each turn
    then reads as a final answer and the run would finish with every episode at 0 and no error."""
    sampled = 0
    armed = True

    async def sample(messages: list[dict[str, Any]], tools: list[dict[str, Any]], n: int) -> list[Turn]:
        nonlocal sampled, armed
        turns = await policy(messages, tools, n)
        if armed:
            if any(turn.tool_calls for turn in turns):
                armed = False
            else:
                sampled += len(turns)
                if sampled >= limit:
                    raise RuntimeError(
                        f"{sampled} sampled turns hold no parsed tool call. Serve the model with its family's tool "
                        "and reasoning parsers (Nemotron 3.5: --tool-call-parser qwen3_coder --reasoning-parser "
                        "nemotron_v3 with --enable-auto-tool-choice), and the chat template it was trained under."
                    )
        return turns

    return sample


def verify_run_settings(out_path: str, settings: dict[str, Any]) -> None:
    """Writes ``<out>.meta.json`` with ``settings`` for a new ``out_path``; raises when an existing one was written
    under other settings or with none recorded, since a resume would take its rows for this run's."""
    meta_path = out_path + ".meta.json"
    settings = json.loads(json.dumps(settings))  # the form the file reads back as
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            recorded = json.load(f)
        if recorded != settings:
            changed = sorted(k for k in recorded.keys() | settings.keys() if recorded.get(k) != settings.get(k))
            raise ValueError(
                f"{out_path} was written under other settings ({', '.join(changed)} differ; recorded in {meta_path}). "
                "Pass another --out for a new run."
            )
        return
    if os.path.exists(out_path):
        raise ValueError(f"{out_path} exists with no {meta_path} recording its settings. Pass another --out.")
    with open(meta_path, "w") as f:
        json.dump(settings, f, indent=2, sort_keys=True)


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


def episode_grade(trajectory: Trajectory) -> float:
    """The environment's grade of a finished episode, without the reward's tool-call shaping: ``sparkpilot_score`` of
    a completed one, else 0."""
    outcome = trajectory.info.get(SPARK_OUTCOME_KEY)
    if not trajectory.info.get(COMPLETED_KEY) or outcome is None:
        return 0.0
    return sparkpilot_score(outcome)


def sft_rows(
    episodes: Sequence[tuple[float, list[list[dict[str, Any]]]]],
    tools: list[dict[str, Any]],
    *,
    min_score: float = 0.5,
) -> list[dict[str, Any]]:
    """The SFT rows of the episodes graded at least ``min_score``, each distinct row once."""
    seen, rows = set(), []
    for grade, turn_rows in episodes:
        if grade < min_score:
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
    ``None`` when the replay did not reach the candidate's turn, for an untrainable turn and for an episode graded
    invalid. A continuation a request fault (``is_request_fault``) broke ends unfinished. Appends the episode's grade
    and SFT rows to ``episodes``."""
    episode_id, step = await _replay(env, row, [*trunk, candidate])
    try:
        messages = step.trajectory.messages
        if len(messages) <= turn_index or messages[turn_index].role != "assistant":
            return None
        if messages[turn_index].untrainable:
            return None
        message = messages[turn_index].to_dict(include_thinking=True)
        while not step.done:
            try:
                (turn,) = await policy(step.observation, tools, 1)
            except Exception as e:
                if not is_request_fault(e):
                    raise
                break  # an episode its own length broke ends unfinished, as the evaluation grades it
            (step,) = await env.step_async([episode_id], [turn.content], [turn.step_context()])
        if step.info.get(EPISODE_INVALID_KEY):
            return None
        if episodes is not None:
            episodes.append((episode_grade(step.trajectory), _turn_rows(env, step.trajectory.messages)))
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
    branch's grade and SFT rows are appended to ``episodes``. The trunk grows by the first candidate whose branch
    scored, and stops when none did or a request fault broke the sampling of the group."""
    tools = env.get_tools_schema()
    trunk: list[Turn] = []
    rows = []
    for turn in range(branch_turns):
        episode_id, step = await _replay(env, row, trunk)
        env.cleanup([episode_id])
        if step.done:
            break
        prompt = step.observation
        try:
            sampled = await policy(prompt, tools, group_size)
        except Exception as e:
            if not is_request_fault(e):
                raise
            break
        candidates = [c for c in sampled if not c.cut]
        if not candidates:
            break
        branches = await asyncio.gather(
            *(_branch(env, row, policy, tools, trunk, c, len(prompt), episodes) for c in candidates)
        )
        scored = [b for b in branches if b is not None]
        if not scored:
            break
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
        trunk.append(next(c for c, b in zip(candidates, branches, strict=True) if b is not None))
    return rows


def _resume(out_path: str, sft_out_path: str | None) -> set[str]:
    """The dataset rows ``<out>.done`` lists; cuts each output file back to its size after the last of them, and
    ``<out>.done`` back to its last whole line, dropping what a crash wrote past them."""
    done_path, entries, whole = out_path + ".done", [], 0
    if os.path.exists(done_path):
        with open(done_path) as f:
            for line in f:
                if not line.endswith("\n"):  # torn by a crash mid-write
                    break
                entries.append(line.rstrip("\n").split("\t"))
                whole += len(line.encode())
        if os.path.getsize(done_path) > whole:
            with open(done_path, "r+") as f:
                f.truncate(whole)
    sizes = (int(entries[-1][1]), int(entries[-1][2])) if entries else (0, 0)
    for path, size in zip((out_path, sft_out_path), sizes, strict=True):
        if path and os.path.exists(path) and os.path.getsize(path) > size:
            with open(path, "r+") as f:
                f.truncate(size)
    return {entry[0] for entry in entries}


def _append(path: str, lines: Sequence[str]) -> int:
    """Appends ``lines`` to ``path`` and syncs it; returns the file's size."""
    with open(path, "a") as f:
        f.writelines(lines)
        f.flush()
        os.fsync(f.fileno())
    return os.path.getsize(path)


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
    sft_min_score: float = 0.5,
    settings: dict[str, Any],
) -> int:
    """Append the offline GRPO rows of ``rows`` to ``out_path`` (and SFT rows to ``sft_out_path``), skipping the
    dataset rows ``<out_path>.done`` lists; returns the number of offline GRPO rows written. ``settings`` describes
    the run (``verify_run_settings``)."""
    require_distinct_job_ids(rows)
    verify_run_settings(out_path, settings)
    done = _resume(out_path, sft_out_path)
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
        sft = sft_rows(episodes, env.get_tools_schema(), min_score=sft_min_score) if sft_out_path else []
        async with lock:
            out_size = _append(out_path, [json.dumps(group) + "\n" for group in groups])
            sft_size = _append(sft_out_path, [json.dumps(r) + "\n" for r in sft]) if sft_out_path else 0
            # Published last: a row counts as done only once both files hold all of it.
            _append(out_path + ".done", [f"{row['spark_job_id']}\t{out_size}\t{sft_size}\n"])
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
    parser.add_argument(
        "--sft-min-score", type=float, default=0.5, help="Lowest episode grade (without tool shaping) for --sft-out"
    )
    parser.add_argument("--group-size", type=int, default=8, help="Candidates per decision point (at least 2)")
    parser.add_argument("--branch-turns", type=int, default=4, help="Decision points per dataset row")
    parser.add_argument("--concurrency", type=int, default=16, help="Dataset rows collected at once")
    parser.add_argument("--limit", type=int, default=None, help="Collect a random sample of this many rows")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--request-timeout", type=float, default=300.0, help="Seconds a policy request may take")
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
    policy = watch_tool_parser(
        openai_policy(
            args.base_url,
            args.model,
            api_key=args.api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            request_timeout=args.request_timeout,
        )
    )
    settings = {
        key: getattr(args, key)
        for key in ("model", "dataset", "limit", "seed", "temperature", "max_tokens", "group_size", "branch_turns")
    }
    settings.update(sft_out=args.sft_out, sft_min_score=args.sft_min_score, env_kwargs=args.env_kwargs)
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
            sft_min_score=args.sft_min_score,
            settings=settings,
        )
    )
    print(f"wrote {written} rows to {args.out}")


if __name__ == "__main__":
    main()
