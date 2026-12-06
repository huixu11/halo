"""How far the prompts of a split's held-out items repeat its training prompts: a held-out prompt is exact when a
training prompt reads the same, and differs in metric values alone when only the values of its runtime metrics,
numbers or text, set it apart; each count says how many of them also share the training prompt's target answer.
Usage: ``python scripts/environments/spark_recovery/prompt_overlap.py [--table <dir>] --split <file>`` prints one
JSON line."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/environments/spark_recovery/prompt_overlap.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.environments.spark_recovery.items import build_items  # noqa: E402
from scripts.environments.spark_recovery.prompts import (  # noqa: E402
    USER_TEMPLATE,
    build_messages,
    distinct_prompt_runs,
)
from scripts.environments.spark_recovery.published_table import TABLE_HELP, resolve_table_dir  # noqa: E402
from scripts.environments.spark_recovery.replay_table import ReplayTable, load_replay_table  # noqa: E402
from scripts.environments.spark_recovery.scenario_split import ScenarioSplit, load_scenario_split  # noqa: E402
from scripts.environments.spark_recovery.training_data import target_action  # noqa: E402

# The line that opens the metrics of a user message, which end it.
METRICS_HEADING = USER_TEMPLATE.rpartition("{metrics}")[0].rpartition("\n\n")[2]
EXACT = "exact"
METRIC_VALUES = "differs_in_metric_values_alone"


@dataclass(frozen=True)
class Prompt:
    """One user message an item shows: its ``text``, the ``frame`` left once its metric values are taken out, the
    item's job template and the target ``answer`` training teaches for the item."""

    job: str
    text: str
    frame: str
    answer: str


def build_prompts(table: ReplayTable, scenario_ids: Collection[str]) -> list[Prompt]:
    """Every distinct user message of every item of ``scenario_ids``, in item order and then repeat order: one per run
    :func:`distinct_prompt_runs` gives the item, and an item's prompts are its own even where another item's read the
    same."""
    prompts = []
    for item in build_items(table, scenario_ids=scenario_ids):
        job = table.require_scenario(item.scenario_id).job
        answer = table.space.format_action(target_action(table, item))
        for run in distinct_prompt_runs(table, item):
            text = build_messages(table, item, run)[-1]["content"]
            head, heading, _ = text.rpartition(METRICS_HEADING)
            prompts.append(Prompt(job, text, head + heading + "\n".join(run.metrics), answer))
    return prompts


def _answers_by(prompts: Sequence[Prompt], key: str) -> dict[str, set[str]]:
    answers: dict[str, set[str]] = {}
    for prompt in prompts:
        answers.setdefault(getattr(prompt, key), set()).add(prompt.answer)
    return answers


def _count_overlap(heldout: Sequence[Prompt], train: Sequence[Prompt]) -> dict[str, object]:
    by_text, by_frame = _answers_by(train, "text"), _answers_by(train, "frame")
    counts = {kind: {"prompts": 0, "same_answer": 0} for kind in (EXACT, METRIC_VALUES)}
    for prompt in heldout:
        if prompt.text in by_text:
            kind, answers = EXACT, by_text[prompt.text]
        elif prompt.frame in by_frame:
            kind, answers = METRIC_VALUES, by_frame[prompt.frame]
        else:
            continue
        counts[kind]["prompts"] += 1
        counts[kind]["same_answer"] += prompt.answer in answers
    return {"heldout_prompts": len(heldout), **counts}


def build_overlap_report(table: ReplayTable, split: ScenarioSplit) -> Mapping[str, object]:
    """The overlap of ``split``'s held-out prompts with its training prompts: the number of training prompts, and
    overall and per job template of the held-out scenarios, the number of held-out prompts, how many are exact and
    how many differ in metric values alone, and of each how many share a twin's target answer. Both prompt counts are
    per item, so a prompt two items show counts twice."""
    train, heldout = build_prompts(table, split.train), build_prompts(table, split.heldout)
    jobs = sorted({prompt.job for prompt in heldout})
    return {
        "train_prompts": len(train),
        **_count_overlap(heldout, train),
        "per_job": {job: _count_overlap([prompt for prompt in heldout if prompt.job == job], train) for job in jobs},
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, help=TABLE_HELP)
    parser.add_argument("--split", type=Path, required=True, help="The scenario split's JSON file.")
    options = parser.parse_args(argv)
    table = load_replay_table(resolve_table_dir(options.table))
    print(json.dumps(build_overlap_report(table, load_scenario_split(options.split, table))))


if __name__ == "__main__":
    main()
