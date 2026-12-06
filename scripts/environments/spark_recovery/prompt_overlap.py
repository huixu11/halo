"""How far the prompts of a split's held-out items repeat its training prompts: a held-out prompt counts at the
narrowest kind it meets, exact when a training prompt reads the same, differing in metric values alone when only the
values of its runtime metrics, numbers or text, set it apart, and in failure numbers and metric values alone when the
numbers of its failure text do too; each count says how many share a twin's target answer. Usage: ``python
scripts/environments/spark_recovery/prompt_overlap.py [--table <dir>] --split <file>`` prints one JSON line."""

from __future__ import annotations

import argparse
import json
import re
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

NUMBER = re.compile(r"\d+(?:\.\d+)?")
# Each kind of overlap, narrowest first, with the Prompt field a held-out prompt shares with a training prompt at it.
KINDS = (
    ("exact", "text"),
    ("differs_in_metric_values_alone", "frame"),
    ("differs_in_failure_numbers_and_metric_values_alone", "masked_frame"),
)


def _section_heading(name: str) -> str:
    """The line of :data:`USER_TEMPLATE` that opens the section holding field ``name``."""
    return USER_TEMPLATE.rpartition(f"{{{name}}}")[0].rpartition("\n\n")[2]


# The lines that open a user message's failure text and its metrics, its last two sections.
FAILURE_HEADING = _section_heading("failure")
METRICS_HEADING = _section_heading("metrics")


@dataclass(frozen=True)
class Prompt:
    """One user message an item shows: its ``text``, the ``frame`` left once its metric values are taken out, the
    ``masked_frame``, that frame with each number of its failure text replaced by ``0``, the item's job template and
    the target ``answer`` training teaches for the item."""

    job: str
    text: str
    frame: str
    masked_frame: str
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
            metric_names = "\n".join(run.metrics)
            before, failure_heading, failure = head.rpartition(FAILURE_HEADING)
            # "0", not a mark such as "#": a number itself, so two failure texts read alike once replaced exactly when
            # numbers alone set them apart, and no character of a failure text can be mistaken for the mark.
            masked = before + failure_heading + NUMBER.sub("0", failure) + heading + metric_names
            prompts.append(Prompt(job, text, head + heading + metric_names, masked, answer))
    return prompts


def _answers_by(prompts: Sequence[Prompt], field: str) -> dict[str, set[str]]:
    answers: dict[str, set[str]] = {}
    for prompt in prompts:
        answers.setdefault(getattr(prompt, field), set()).add(prompt.answer)
    return answers


def _count_overlap(heldout: Sequence[Prompt], train: Sequence[Prompt]) -> dict[str, object]:
    ladder = [(kind, field, _answers_by(train, field)) for kind, field in KINDS]
    counts = {kind: {"prompts": 0, "same_answer": 0} for kind, _ in KINDS}
    for prompt in heldout:
        for kind, field, answers in ladder:
            if (key := getattr(prompt, field)) in answers:
                counts[kind]["prompts"] += 1
                counts[kind]["same_answer"] += prompt.answer in answers[key]
                break
    return {"heldout_prompts": len(heldout), **counts}


def build_overlap_report(table: ReplayTable, split: ScenarioSplit) -> Mapping[str, object]:
    """The overlap of ``split``'s held-out prompts with its training prompts: the number of training prompts, and
    overall and per job template of the held-out scenarios, the number of held-out prompts, how many are exact, how
    many differ in metric values alone and how many in failure numbers and metric values alone, each counted at the
    narrowest kind it meets, and of each how many share a twin's target answer. Both prompt counts are per item, so a
    prompt two items show counts twice."""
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
