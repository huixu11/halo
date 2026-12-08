#!/usr/bin/env python
"""SparkPilot episodes with no model: a scripted policy reads the job's summary, reruns it unchanged and answers, on
the first rows that start from an injected fault, which a plain rerun fixes. Its replies stand in for a served model's
in the eval runner ``eval_env.py`` drives, so it checks the tool loop and the Spark service end to end and records the
episodes as ``eval_env.py --save_trajectories`` does.

    python scripts/environments/sparkpilot/scripted_episodes.py --num_examples 2 \\
        --env_kwargs '{"backend": "replay"}' --save_trajectories <run>/trajectories.jsonl
"""

import argparse
import asyncio
import json
import logging
import types
from typing import Any

from openai.types.chat import ChatCompletion

from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.eval_runner import collect_results, write_trajectories_jsonl
from halo.environments.tasks.sparkpilot_service.client import EVAL_PATH
from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)

_ENV_TYPE = "sparkpilot"
# Each turn as a served model's reply carries it: the text the model wrote and the tool calls parsed from it.
SCRIPTED_TURNS = (
    ("", [{"id": "call-summary", "type": "function", "function": {"name": "get_summary", "arguments": "{}"}}]),
    ("", [{"id": "call-rerun", "type": "function", "function": {"name": "rerun", "arguments": "{}"}}]),
    ("The first run failed on an injected fault, not on its config, so a rerun of the same job fixed it.", []),
)


def select_fault_rows(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """The first ``count`` rows that start from an injected fault. Raises ValueError unless ``count`` is positive and
    the rows hold that many."""
    if count < 1:
        raise ValueError(f"--num_examples {count}: play at least one row")
    selected = [row for row in rows if row["fault"] != "none"][:count]
    if len(selected) < count:
        raise ValueError(
            f"--num_examples {count}: the rows hold {len(selected)} that start from an injected fault; pass a "
            f"smaller --num_examples"
        )
    return selected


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


async def scripted_completion(**request: Any) -> ChatCompletion:
    """The scripted turn a chat-completions request asks for, the one after the assistant turns its messages hold, as
    the chat completion a served model replies with. Raises IndexError once the script holds no turn left."""
    turn = sum(message.get("role") == "assistant" for message in request["messages"])
    if turn >= len(SCRIPTED_TURNS):
        raise IndexError(
            f"the scripted policy plays {len(SCRIPTED_TURNS)} turns; the episode asked for turn {turn + 1}"
        )
    text, tool_calls = SCRIPTED_TURNS[turn]
    return ChatCompletion.model_validate(
        {
            "id": f"scripted-{turn}",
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
        "--num_examples",
        type=int,
        default=1,
        help="How many rows to play, the first that start from an injected fault (default: %(default)s).",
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
        rows = select_fault_rows([json.loads(line) for line in file if line.strip()], args.num_examples)
    env_kwargs = json.loads(args.env_kwargs)
    env = build_environment(_ENV_TYPE, env_kwargs)
    num_samples = 1
    completions = types.SimpleNamespace(create=scripted_completion)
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
        "env_type": _ENV_TYPE,
        "dataset": args.dataset,
        "max_turns": env.max_turns,
        "num_samples": num_samples,
        "system_prompt": env.system_prompt,
        "tools": env.get_tools_schema(),
        "env_kwargs": env_kwargs,
    }
    count = write_trajectories_jsonl(args.save_trajectories, meta, results)
    logger.info("Wrote %d scripted episodes to %s", count, args.save_trajectories)


if __name__ == "__main__":
    main()
