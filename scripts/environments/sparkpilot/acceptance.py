#!/usr/bin/env python
"""The acceptance check of a SparkPilot end-to-end run: which episodes closed the loop, the model calling a tool, the
tool running a Spark job, its result coming back to the model and the environment judging the episode.

    python scripts/environments/sparkpilot/acceptance.py --trajectories <run>/trajectories.jsonl \\
        --output_path <run>/report.json

It reads the trajectories file ``eval_env.py --save_trajectories`` or ``scripted_episodes.py`` writes, prints one
JSON report and exits 1 when no episode closed the loop.
"""

import argparse
import collections
import json
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    REWARD_COMPONENTS_KEY,
)
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY, read_trajectories_jsonl
from halo.environments.tasks.sparkpilot import SPARK_OUTCOME_KEY
from halo.environments.tasks.sparkpilot_service.evaluate import is_fixed
from halo.environments.tools.definitions import TOOL_ERROR_PREFIX
from halo.log import configure_cli_logging
from halo.rewards.terms import OBJECTIVE_REWARD_KEY


def _tool_calls(messages: list[dict[str, Any]]) -> list[tuple[dict[str, Any], int | None]]:
    """Every tool call of an episode in order, with the index of its result: the tool message carrying the call's id
    among those right after the turn that made the call, or None when none does."""
    calls = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        results: dict[str, int] = {}
        following = index + 1
        while following < len(messages) and messages[following].get("role") == "tool":
            if call_id := messages[following].get("tool_call_id"):
                results.setdefault(call_id, following)
            following += 1
        calls += [(call, results.get(call.get("id"))) for call in message.get("tool_calls") or ()]
    return calls


def episode_facts(record: dict[str, Any]) -> dict[str, Any]:
    """What one episode line of a trajectories file shows. It is judged when the environment kept its outcome or
    marked it invalid, unless its driver lost it (a generation error), which the eval leaves unscored. It closes the
    loop when it holds a Spark run (a ``rerun`` call whose result is no tool error), an assistant turn after that run's
    result that holds text or a tool call, and the outcome the environment kept, and the environment did not mark it
    invalid; an episode its driver lost or recorded without its trajectory never does. It is fixed when it closes the
    loop and ``is_fixed`` counts it fixed, as the grader does. A judged episode carries the environment's
    own grade, its objective reward term, None when the line records none."""
    messages = record.get("messages") or []
    calls = _tool_calls(messages)
    names = [(call.get("function") or {}).get("name") for call, _ in calls]
    results = [index for _, index in calls if index is not None]
    spark_runs = [
        index
        for name, (_, index) in zip(names, calls, strict=True)
        if name == "rerun"
        and index is not None
        and not str(messages[index].get("content") or "").startswith(TOOL_ERROR_PREFIX)
    ]
    # An empty turn, which the environment nudges, answers nothing.
    last_reply = max(
        (
            index
            for index, message in enumerate(messages)
            if message.get("role") == "assistant"
            and (str(message.get("content") or "").strip() or message.get("tool_calls"))
        ),
        default=-1,
    )
    answered = bool(spark_runs) and last_reply > min(spark_runs)
    info = record.get("info") or {}
    outcome = info.get(SPARK_OUTCOME_KEY)
    invalid = (
        str(info.get(EPISODE_INVALID_REASON_KEY, "no reason recorded")) if info.get(EPISODE_INVALID_KEY) else None
    )
    generation_error = record.get(GENERATION_ERROR_KEY)
    judged = None
    if generation_error is None and (outcome is not None or invalid is not None):
        judged = {
            "completed": bool(info.get(COMPLETED_KEY)),
            "invalid": invalid,
            "reward": record.get("reward"),
            "objective": (info.get(REWARD_COMPONENTS_KEY) or {}).get(OBJECTIVE_REWARD_KEY),
            "final_status": (outcome or {}).get("final_status"),
            "final_correct": (outcome or {}).get("final_correct"),
        }
    closes_loop = generation_error is None and answered and outcome is not None and invalid is None
    return {
        "index": record.get("index"),
        "id": record.get("id"),
        "group": record.get("group"),
        "sample_index": record.get("sample_index"),
        "recorded": "messages" in record,
        "generation_error": generation_error,
        "tool_calls": {"count": len(calls), "names": names},
        "spark_runs": {
            "count": len(spark_runs),
            "answered": answered,
            "outcome_reruns": None if outcome is None else outcome.get("reruns"),
        },
        "observations": {"count": len(results)},
        "judged": judged,
        "closes_loop": closes_loop,
        "fixed": closes_loop and is_fixed({**outcome, "completed": judged["completed"]}),
    }


def _totals(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """How many of ``episodes`` show each fact, and the mean objective of those judged and not marked invalid: None
    when there are none, or one of them carries no objective."""
    judged = [episode["judged"] for episode in episodes if episode["judged"] is not None]
    objectives = [facts["objective"] for facts in judged if facts["invalid"] is None]
    return {
        "episodes": len(episodes),
        "unrecorded": sum(not episode["recorded"] for episode in episodes),
        "generation_errors": sum(episode["generation_error"] is not None for episode in episodes),
        "with_tool_calls": sum(episode["tool_calls"]["count"] > 0 for episode in episodes),
        "with_spark_runs": sum(episode["spark_runs"]["count"] > 0 for episode in episodes),
        "with_answered_spark_runs": sum(episode["spark_runs"]["answered"] for episode in episodes),
        "judged": len(judged),
        "completed": sum(facts["completed"] for facts in judged),
        "invalid": sum(facts["invalid"] is not None for facts in judged),
        "closed_loop": sum(episode["closes_loop"] for episode in episodes),
        "fixed": sum(episode["fixed"] for episode in episodes),
        "mean_objective": None if not objectives or None in objectives else sum(objectives) / len(objectives),
    }


def build_report(meta: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """The report on a run's meta line and episode lines: the environment options the run played under, the totals
    over the run and over each group, and each episode's facts."""
    episodes = [episode_facts(record) for record in records]
    groups = collections.defaultdict(list)
    for episode in episodes:
        groups[str(episode["group"])].append(episode)
    return {
        "env_kwargs": meta.get("env_kwargs"),
        "totals": _totals(episodes),
        "by_group": {group: _totals(groups[group]) for group in sorted(groups)},
        "episodes": episodes,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report which SparkPilot episodes closed the tool loop.")
    parser.add_argument(
        "--trajectories",
        required=True,
        help="The trajectories JSONL file of the run: eval_env.py's --save_trajectories or scripted_episodes.py's.",
    )
    parser.add_argument("--output_path", default=None, help="Optional JSON file to write the report to as well.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """0 when at least one episode closed the loop, else 1. Raises ValueError when the trajectories file does not open
    with the meta line every trajectories file starts with."""
    configure_cli_logging()
    args = parse_args(argv)
    meta, records = read_trajectories_jsonl(args.trajectories)
    if not meta:
        raise ValueError(
            f"{args.trajectories} does not open with a meta line: pass the file --save_trajectories writes"
        )
    report = build_report(meta, records)
    text = json.dumps(report, indent=2)
    print(text)
    if args.output_path:
        Path(args.output_path).write_text(f"{text}\n", encoding="utf-8")
    return 0 if report["totals"]["closed_loop"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
