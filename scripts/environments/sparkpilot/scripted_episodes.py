#!/usr/bin/env python
"""SparkPilot episodes with no model: a scripted policy reads the job's summary, reruns it unchanged and answers, on
the first rows that start from an injected fault, which a plain rerun fixes. It checks the tool loop and the Spark
service end to end and records the episodes as ``eval_env.py --save_trajectories`` does.

    python scripts/environments/sparkpilot/scripted_episodes.py --num_examples 2 \\
        --env_kwargs '{"backend": "replay"}' --save_trajectories <run>/trajectories.jsonl
"""

import argparse
import asyncio
import json
import logging
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.registry import build_environment
from halo.environments.rollouts.eval_runner import EVAL_STATS_KEY, serialize_trajectory, write_trajectories_jsonl
from halo.environments.tasks.sparkpilot import SPARK_OUTCOME_KEY, SparkPilotEnvironment
from halo.environments.tasks.sparkpilot_service.client import EVAL_PATH
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY
from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)

_ENV_TYPE = "sparkpilot"
# Each turn as the engine hands it to the environment: the text the model wrote and the tool calls parsed from it.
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


async def play_episode(env: SparkPilotEnvironment, row: dict[str, Any]) -> dict[str, Any]:
    """The scripted episode of ``row`` as the eval records a sample: its reward, whether its last rerun produced the
    job's correct result, its counts and its trajectory."""
    (episode_id,), _ = await env.reset_async([row["prompt"]], [{"spark_job_id": row["spark_job_id"]}])
    try:
        generations = 0
        for action, tool_calls in SCRIPTED_TURNS:
            (step,) = await env.step_async([episode_id], [action], [{"tool_calls": tool_calls}])
            generations += 1
            if step.done:
                break
    finally:
        env.cleanup([episode_id])
    trajectory = step.trajectory
    outcome = trajectory.info.get(SPARK_OUTCOME_KEY) or {}
    stats = {"generations": generations, "tool_calls": trajectory.info.get(TOTAL_TOOL_CALLS_KEY, 0)}
    trajectory.info[EVAL_STATS_KEY] = stats
    return {
        "reward": trajectory.total_reward,
        "success": bool(trajectory.info.get(COMPLETED_KEY) and outcome.get("final_correct")),
        "stats": stats,
        "trajectory": serialize_trajectory(trajectory),
    }


async def play_rows(env: SparkPilotEnvironment, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One result per row, one episode at a time, shaped as the eval's: ``{"id", "group", "samples"}``."""
    return [
        {"id": row["spark_job_id"], "group": row["job"], "samples": [await play_episode(env, row)]} for row in rows
    ]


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


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    with open(args.dataset, encoding="utf-8") as file:
        rows = select_fault_rows([json.loads(line) for line in file if line.strip()], args.num_examples)
    env_kwargs = json.loads(args.env_kwargs)
    env = build_environment(_ENV_TYPE, env_kwargs)
    try:
        results = asyncio.run(play_rows(env, rows))
    finally:
        env.close()
    meta = {
        "policy": "scripted",
        "env_type": _ENV_TYPE,
        "dataset": args.dataset,
        "max_turns": env.max_turns,
        "system_prompt": env.system_prompt,
        "tools": env.get_tools_schema(),
        "env_kwargs": env_kwargs,
    }
    count = write_trajectories_jsonl(args.save_trajectories, meta, results)
    logger.info("Wrote %d scripted episodes to %s", count, args.save_trajectories)


if __name__ == "__main__":
    main()
