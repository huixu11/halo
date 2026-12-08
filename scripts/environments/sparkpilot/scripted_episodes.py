#!/usr/bin/env python
"""SparkPilot episodes with no model, played by a scripted policy: ``rerun`` reads the job's summary, reruns it
unchanged and answers, and ``rules`` repairs the job's config by the fixed rules of ``repair_rules.py``. Its replies
stand in for a served model's in the eval runner ``eval_env.py`` drives, so it checks the tool loop and the Spark
service end to end and records the episodes as ``eval_env.py --save_trajectories`` does.

    python scripts/environments/sparkpilot/scripted_episodes.py --num_examples 2 \\
        --env_kwargs '{"backend": "replay"}' --save_trajectories <run>/trajectories.jsonl
"""

import argparse
import asyncio
import functools
import json
import logging
import types
from collections.abc import Callable
from typing import Any, get_args

from openai.types.chat import ChatCompletion

from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import collect_results, write_trajectories_jsonl
from halo.environments.tasks.sparkpilot_service.client import EVAL_PATH
from halo.environments.tools.definitions import TOOL_ERROR_PREFIX
from halo.log import configure_cli_logging
from scripts.environments.sparkpilot.episode_run import ScriptedPolicy, ScriptedStart
from scripts.environments.sparkpilot.repair_rules import resolve_repair_turn

logger = logging.getLogger(__name__)

_ENV_TYPE = "sparkpilot"
# The rerun policy's rerun call, whose result its answer reads.
_RERUN_CALL = {"id": "call-rerun", "type": "function", "function": {"name": "rerun", "arguments": "{}"}}
# Each turn of the rerun policy as a served model's reply carries it: the text the model wrote and the tool calls
# parsed from it.
SCRIPTED_TURNS = (
    ("", [{"id": "call-summary", "type": "function", "function": {"name": "get_summary", "arguments": "{}"}}]),
    ("", [_RERUN_CALL]),
    ("The job was rerun once with no change to its config or its code.", []),
)
START_FILTERS: dict[ScriptedStart, Callable[[dict[str, Any]], bool]] = {
    "fault": lambda row: row["fault"] != "none",
    "any": lambda row: True,
}

# A policy's turn after a chat-completions request's messages: its text and its tool calls.
TurnResolver = Callable[[list[dict[str, Any]]], tuple[str, list[dict[str, Any]]]]


def resolve_rerun_turn(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """The rerun policy's turn after the assistant turns ``messages`` holds: its text and its tool calls, or, once its
    rerun came back as a tool error, the answer that quotes the refusal. Raises IndexError once the script holds no
    turn left."""
    turn = sum(message.get("role") == "assistant" for message in messages)
    if turn >= len(SCRIPTED_TURNS):
        raise IndexError(f"the rerun policy plays {len(SCRIPTED_TURNS)} turns; the episode asked for turn {turn + 1}")
    result = next((message["content"] for message in messages if message.get("tool_call_id") == _RERUN_CALL["id"]), "")
    if result.startswith(TOOL_ERROR_PREFIX):
        return f'The job was not rerun: the rerun call was refused with "{result}".', []
    return SCRIPTED_TURNS[turn]


POLICY_TURNS: dict[ScriptedPolicy, TurnResolver] = {"rerun": resolve_rerun_turn, "rules": resolve_repair_turn}


def select_scripted_rows(rows: list[dict[str, Any]], start: ScriptedStart, count: int) -> list[dict[str, Any]]:
    """The first ``count`` rows that ``start`` admits, or every one at ``count`` 0. Raises ValueError when ``count``
    is negative, when ``start`` admits none of the rows, or when it admits fewer than ``count``."""
    if count < 0:
        raise ValueError(f"--num_examples {count}: pass how many rows to play, or 0 to play every one")
    admitted = [row for row in rows if START_FILTERS[start](row)]
    if not admitted:
        raise ValueError(
            f"--start {start} admits none of the {len(rows)} rows: pass another --start, or a --dataset holding rows "
            f"it admits"
        )
    if count > len(admitted):
        raise ValueError(
            f"--num_examples {count}: --start {start} admits {len(admitted)} of the {len(rows)} rows; pass "
            f"--num_examples {len(admitted)} or fewer, or 0 to play every one"
        )
    return admitted[:count] if count else admitted


def build_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The eval's example of each row, as the field flags of the served policy's episodes command build it: the
    prompt, the job's id as context, the job as group and the job's id as id."""
    return [
        {
            "prompt": row["prompt"],
            "context": {"spark_job_id": row["spark_job_id"]},
            "group": row["job"],
            "id": row["spark_job_id"],
        }
        for row in rows
    ]


async def scripted_completion(resolve_turn: TurnResolver, **request: Any) -> ChatCompletion:
    """The turn ``resolve_turn`` takes after a chat-completions request's messages, as the chat completion a served
    model replies with."""
    messages = request["messages"]
    text, tool_calls = resolve_turn(messages)
    return ChatCompletion.model_validate(
        {
            "id": f"scripted-{len(messages)}",
            "object": "chat.completion",
            "created": 0,
            "model": "scripted",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                    "message": {"role": "assistant", "content": text, "tool_calls": tool_calls or None},
                }
            ],
        }
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play scripted SparkPilot episodes and record their trajectories.")
    parser.add_argument(
        "--dataset",
        default=EVAL_PATH,
        help="SparkPilot rows as a local JSONL file (default: the eval rows the Spark service package ships).",
    )
    parser.add_argument(
        "--policy",
        choices=get_args(ScriptedPolicy),
        default="rerun",
        help="rerun reads the job's summary, reruns it unchanged and answers; rules repairs its config by the fixed "
        "rules of repair_rules.py (default: %(default)s).",
    )
    parser.add_argument(
        "--start",
        choices=get_args(ScriptedStart),
        default="fault",
        help="The rows to play from: fault, those that start from an injected fault; any, every row (default: "
        "%(default)s).",
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=1,
        help="How many rows to play, the first that --start admits; 0 plays every one (default: %(default)s).",
    )
    parser.add_argument(
        "--env_kwargs",
        default="{}",
        help='JSON dict of sparkpilot environment options, such as {"backend": "live"} for the Spark service.',
    )
    parser.add_argument(
        "--save_trajectories",
        required=True,
        help="JSONL path to record the episodes to: a meta line, then one episode per line.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    configure_cli_logging()
    args = parse_args(argv)
    with open(args.dataset, encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    rows = select_scripted_rows(rows, args.start, args.num_examples)
    env_kwargs = json.loads(args.env_kwargs)
    env = build_environment(_ENV_TYPE, env_kwargs)
    num_samples = 1
    completions = types.SimpleNamespace(create=functools.partial(scripted_completion, POLICY_TURNS[args.policy]))
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))
    try:
        results = asyncio.run(
            collect_results(
                env,
                build_examples(rows),
                client,
                rollout=RolloutConfig(),
                num_samples=num_samples,
                collect_trajectories=True,
            )
        )
    finally:
        env.close()
    # No sampling setting reaches a scripted turn, so the line records none.
    meta = {
        "policy": "scripted",
        "scripted_policy": args.policy,
        "env_type": _ENV_TYPE,
        "dataset": args.dataset,
        "max_turns": env.max_turns,
        "num_samples": num_samples,
        "system_prompt": env.system_prompt,
        "tools": env.get_tools_schema(),
        "env_kwargs": env_kwargs,
    }
    count = write_trajectories_jsonl(args.save_trajectories, meta, results)
    logger.info("Wrote %d episodes of the %s policy to %s", count, args.policy, args.save_trajectories)


if __name__ == "__main__":
    main()
