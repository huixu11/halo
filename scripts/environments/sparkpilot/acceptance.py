#!/usr/bin/env python
"""The acceptance check of a SparkPilot end-to-end run: which episodes closed the loop, the model calling a tool, the
tool running a Spark job, its result coming back to the model and the environment judging the episode.

    python scripts/environments/sparkpilot/acceptance.py --trajectories <run>/trajectories.jsonl \\
        --output_path <run>/report.json

It reads the trajectories file ``eval_env.py --save_trajectories`` or ``scripted_episodes.py`` writes, prints one
JSON report and exits 1 when no episode closed the loop.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY
from halo.environments.tasks.sparkpilot import SPARK_OUTCOME_KEY
from halo.environments.tools.definitions import TOOL_ERROR_PREFIX
from halo.log import configure_cli_logging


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
    """What one episode line of a trajectories file shows. It closes the loop when it holds a tool call, a Spark run
    (a ``rerun`` call whose result is no tool error), an assistant turn after a call's result and the outcome the
    environment judged it on; an episode its driver lost (a generation error) never does. It is fixed when it closes
    the loop and its last rerun produced the job's correct result."""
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
    last_turn = max(
        (index for index, message in enumerate(messages) if message.get("role") == "assistant"), default=-1
    )
    answered = bool(results) and last_turn > min(results)
    info = record.get("info") or {}
    outcome = info.get(SPARK_OUTCOME_KEY)
    judged = None
    if outcome is not None:
        judged = {
            "completed": bool(info.get(COMPLETED_KEY)),
            "reward": record.get("reward"),
            "final_status": outcome.get("final_status"),
            "final_correct": outcome.get("final_correct"),
        }
    generation_error = record.get(GENERATION_ERROR_KEY)
    closes_loop = generation_error is None and bool(calls) and bool(spark_runs) and answered and judged is not None
    return {
        "index": record.get("index"),
        "id": record.get("id"),
        "group": record.get("group"),
        "sample_index": record.get("sample_index"),
        "generation_error": generation_error,
        "tool_calls": {"count": len(calls), "names": names},
        "spark_runs": {"count": len(spark_runs), "outcome_reruns": None if outcome is None else outcome.get("reruns")},
        "observations": {"count": len(results), "answered": answered},
        "judged": judged,
        "closes_loop": closes_loop,
        "fixed": closes_loop and bool(outcome.get("final_correct")),
    }


def build_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The report on a run's episode lines: how many episodes show each fact, and each episode's facts."""
    episodes = [episode_facts(record) for record in records]
    totals = {
        "episodes": len(episodes),
        "generation_errors": sum(episode["generation_error"] is not None for episode in episodes),
        "with_tool_calls": sum(episode["tool_calls"]["count"] > 0 for episode in episodes),
        "with_spark_runs": sum(episode["spark_runs"]["count"] > 0 for episode in episodes),
        "with_answered_observations": sum(episode["observations"]["answered"] for episode in episodes),
        "judged": sum(episode["judged"] is not None for episode in episodes),
        "closed_loop": sum(episode["closes_loop"] for episode in episodes),
        "fixed": sum(episode["fixed"] for episode in episodes),
    }
    return {"totals": totals, "episodes": episodes}


def read_episode_records(path: Path) -> list[dict[str, Any]]:
    """The episode lines of the trajectories file at ``path``. Raises ValueError when the file does not open with the
    meta line every trajectories file starts with."""
    with path.open(encoding="utf-8") as file:
        lines = [json.loads(line) for line in file if line.strip()]
    if not lines or lines[0].get("type") != "meta":
        raise ValueError(f"{path} does not open with a meta line: pass the file --save_trajectories writes")
    return [line for line in lines[1:] if line.get("type") == "episode"]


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
    """0 when at least one episode closed the loop, else 1."""
    configure_cli_logging()
    args = parse_args(argv)
    report = build_report(read_episode_records(Path(args.trajectories)))
    text = json.dumps(report, indent=2)
    print(text)
    if args.output_path:
        Path(args.output_path).write_text(f"{text}\n", encoding="utf-8")
    return 0 if report["totals"]["closed_loop"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
