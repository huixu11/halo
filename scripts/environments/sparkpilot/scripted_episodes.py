#!/usr/bin/env python
"""SparkPilot episodes with no model, played by a scripted policy: ``rerun`` reads the job's summary, reruns it
unchanged and answers, which fixes a row that starts from an injected fault, and ``rules`` repairs the job's config by
the fixed rules of ``repair_rules.py``. Its replies stand in for a served model's in the eval runner ``eval_env.py``
drives, so it checks the tool loop and the Spark service end to end and records the episodes as ``eval_env.py
--save_trajectories`` does.

    python scripts/environments/sparkpilot/scripted_episodes.py --num_examples 2 \\
        --env_kwargs '{"backend": "replay"}' --save_trajectories <run>/trajectories.jsonl
    python scripts/environments/sparkpilot/scripted_episodes.py --policy rules --start any --num_examples 0 \\
        --env_kwargs '{"backend": "replay"}' --save_trajectories <run>/trajectories.jsonl
"""

import argparse
import asyncio
import functools
import json
import logging
import types
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from openai.types.chat import ChatCompletion

from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import collect_results, write_trajectories_jsonl
from halo.environments.tasks.sparkpilot_service.client import EVAL_PATH
from halo.log import configure_cli_logging
from scripts.environments.sparkpilot.episode_run import SCRIPTED_POLICIES, SCRIPTED_STARTS
from scripts.environments.sparkpilot.repair_rules import resolve_repair_turn

logger = logging.getLogger(__name__)

_ENV_TYPE = "sparkpilot"
# Each turn of the rerun policy as a served model's reply carries it: the text the model wrote and the tool calls
# parsed from it.
SCRIPTED_TURNS = (
    ("", [{"id": "call-summary", "type": "function", "function": {"name": "get_summary", "arguments": "{}"}}]),
    ("", [{"id": "call-rerun", "type": "function", "function": {"name": "rerun", "arguments": "{}"}}]),
    ("The job was rerun once with no change to its config or its code.", []),
)
# The rows each --start admits.
START_FILTERS = {"fault": lambda row: row["fault"] != "none", "any": lambda row: True}


def resolve_rerun_turn(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """The rerun policy's turn after the assistant turns ``messages`` holds: its text and its tool calls. Raises
    IndexError once the script holds no turn left."""
    turn = sum(message.get("role") == "assistant" for message in messages)
    if turn >= len(SCRIPTED_TURNS):
        raise IndexError(f"the rerun policy plays {len(SCRIPTED_TURNS)} turns; the episode asked for turn {turn + 1}")
    return SCRIPTED_TURNS[turn]


# Each policy's turn after a chat-completions request's messages: its text and its tool calls.
POLICY_TURNS = {"rerun": resolve_rerun_turn, "rules": resolve_repair_turn}


def select_scripted_rows(rows: list[dict[str, Any]], start: str, count: int) -> list[dict[str, Any]]:
    """The first ``count`` rows that ``start`` admits, or every one at ``count`` 0. Raises ValueError when ``count``
    is negative, or the rows hold fewer that ``start`` admits, or none."""
    if count < 0:
        raise ValueError(f"--num_examples {count}: pass how many rows to play, or 0 to play every one")
    admitted = [row for row in rows if START_FILTERS[start](row)]
    if not admitted or count > len(admitted):
        raise ValueError(
            f"--num_examples {count}: the rows hold {len(admitted)} that --start {start} admits; pass a smaller "
            f"--num_examples, or a --start or --dataset that admits more"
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


async def scripted_completion(
    resolve_turn: Callable[[list[dict[str, Any]]], tuple[str, list[dict[str, Any]]]], **request: Any
) -> ChatCompletion:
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
        choices=SCRIPTED_POLICIES,
        default="rerun",
        help="rerun reads the job's summary, reruns it unchanged and answers; rules repairs its config by the fixed "
        "rules of repair_rules.py (default: %(default)s).",
    )
    parser.add_argument(
        "--start",
        choices=SCRIPTED_STARTS,
        default="fault",
        help="The rows to play from: fault, those that start from an injected fault, which a plain rerun fixes; any, "
        "every row (default: %(default)s).",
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
    rollout = RolloutConfig()
    completions = types.SimpleNamespace(create=functools.partial(scripted_completion, POLICY_TURNS[args.policy]))
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))
    try:
        results = asyncio.run(
            collect_results(env, build_examples(rows), client, rollout=rollout, collect_trajectories=True)
        )
    finally:
        env.close()
    meta = {
        "policy": "scripted",
        "scripted_policy": args.policy,
        "env_type": _ENV_TYPE,
        "dataset": args.dataset,
        "max_turns": env.max_turns,
        "rollout": asdict(rollout),
        "num_samples": 1,
        "system_prompt": env.system_prompt,
        "tools": env.get_tools_schema(),
        "env_kwargs": env_kwargs,
    }
    count = write_trajectories_jsonl(args.save_trajectories, meta, results)
    logger.info("Wrote %d episodes of the %s policy to %s", count, args.policy, args.save_trajectories)


if __name__ == "__main__":
    main()
