"""Builds the Spark recovery training data from the train scenarios of a split alone: per item and per prompt a failed
run of its start cell shows, an SFT row answering the target and an offline GRPO row of candidates' expected scores.
Usage: ``python scripts/environments/spark_recovery/training_data.py [--table <dir>] --split <file> --output_dir <dir>
[--seed <n>] [--candidates <k>]`` writes ``sft.jsonl`` and ``grpo.jsonl`` and prints one JSON line: the rows per job
template, the share of escalation targets and the spread of the rewards."""

from __future__ import annotations

import argparse
import functools
import json
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/environments/spark_recovery/training_data.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.environments.spark_recovery.action_space import (  # noqa: E402
    Action,
    Escalate,
    Reconfigure,
    configuration_key,
)
from scripts.environments.spark_recovery.baselines import memory_max_answer  # noqa: E402
from scripts.environments.spark_recovery.items import Item, build_items  # noqa: E402
from scripts.environments.spark_recovery.prompts import build_messages, start_runs  # noqa: E402
from scripts.environments.spark_recovery.published_table import TABLE_HELP, resolve_table_dir  # noqa: E402
from scripts.environments.spark_recovery.replay_table import (  # noqa: E402
    ReplayTable,
    RunRecord,
    draw_key,
    draw_number,
    load_replay_table,
)
from scripts.environments.spark_recovery.scenario_split import ScenarioSplit, load_scenario_split  # noqa: E402
from scripts.environments.spark_recovery.scoring import expected_score, expected_score_at_budget  # noqa: E402

# How far below the best expected score a configuration may fall and still be a target.
TARGET_TOLERANCE = 0.05
# Candidate completions per GRPO row, and the seed of their draws from the grid.
CANDIDATES = 8
DRAW_SEED = 0
SFT_FILE = "sft.jsonl"
GRPO_FILE = "grpo.jsonl"

Row = dict[str, object]


@functools.cache
def _near_best_configurations(table: ReplayTable, scenario_id: str, budget: str) -> tuple[Mapping[str, str], ...]:
    """The configurations within ``budget``, in grid order, whose expected score at ``scenario_id`` is at least
    ``1 - TARGET_TOLERANCE`` of the best one's. Cached per (table, scenario, budget), which all its items share."""
    space = table.space
    within = [
        configuration for configuration in space.configurations() if space.is_within_budget(configuration, budget)
    ]
    scores = [
        expected_score_at_budget(table, scenario_id, budget, Reconfigure(configuration)) for configuration in within
    ]
    floor = (1 - TARGET_TOLERANCE) * max(scores)
    return tuple(configuration for configuration, score in zip(within, scores, strict=True) if score >= floor)


def _changed_parameters(start: Mapping[str, str], configuration: Mapping[str, str]) -> int:
    return sum(configuration[name] != start[name] for name in configuration)


def target_action(table: ReplayTable, item: Item) -> Action:
    """The answer training teaches for ``item``: escalation when nothing within its budget succeeds; else, of the
    configurations within the budget whose expected score is at least ``1 - TARGET_TOLERANCE`` of the best one's, the
    one changing the fewest parameters of the start configuration, the first in grid order on a tie. Timing noise
    makes the plain argmax arbitrary among near-equal configurations, and the least change is a label a model can
    learn."""
    if table.best_time(item.scenario_id, item.budget) is None:
        return Escalate()
    near_best = _near_best_configurations(table, item.scenario_id, item.budget)
    target = min(near_best, key=lambda configuration: _changed_parameters(item.start_config, configuration))
    return Reconfigure(dict(target))


def candidate_answers(table: ReplayTable, item: Item, run: RunRecord, count: int, seed: int) -> list[str]:
    """``count`` distinct canonical answers to ``item`` showing ``run``: the target, the escalation, the unchanged
    start configuration and the memory-max answer, then the grid's configurations in the order of :func:`draw_number`
    of their draw key under ``seed``, the item id and the run's repeat, each answer kept where it first comes. Raises
    when the action space holds fewer."""
    space = table.space
    answers = dict.fromkeys(
        [
            space.format_action(target_action(table, item)),
            space.format_action(Escalate()),
            space.format_action(Reconfigure(item.start_config)),
            memory_max_answer(table, item, run),
        ]
    )
    drawn = sorted(
        space.configurations(),
        key=lambda configuration: draw_number(
            draw_key(seed, item.item_id, str(run.repeat), configuration_key(configuration))
        ),
    )
    for configuration in drawn:
        if len(answers) >= count:
            break
        answers.setdefault(space.format_action(Reconfigure(configuration)))
    if len(answers) < count:
        raise ValueError(f"the action space holds {len(answers)} distinct answers, fewer than {count} candidates")
    return list(answers)[:count]


def build_rows(
    table: ReplayTable, split: ScenarioSplit, item: Item, run: RunRecord, count: int, seed: int
) -> tuple[Row, Row]:
    """The SFT row and the offline GRPO row of ``item`` showing ``run``, both carrying the item id, the scenario id
    and the run's repeat: the SFT messages end in the target answer, the GRPO row's ``count`` candidate completions
    carry their expected scores as rewards. Raises on an item of a scenario ``split`` does not train on, and on
    candidates that all score alike, which only a scoring bug yields."""
    if item.scenario_id not in split.train:
        role = "holds out" if item.scenario_id in split.heldout else "reserves"
        raise ValueError(
            f"item {item.item_id} is of scenario {item.scenario_id!r}, which the split {role}: training rows come "
            "from its train scenarios alone"
        )
    prompt = build_messages(table, item, run)
    answers = candidate_answers(table, item, run, count, seed)
    rewards = [expected_score(table, item, table.space.parse_answer(answer)) for answer in answers]
    if len(set(rewards)) < 2:
        raise ValueError(f"every candidate answer to item {item.item_id} scores {rewards[0]}: a scoring bug")
    metadata = {"item_id": item.item_id, "scenario_id": item.scenario_id, "shown_repeat": run.repeat}
    target = table.space.format_action(target_action(table, item))
    sft = {"messages": [*prompt, {"role": "assistant", "content": target}], **metadata}
    grpo = {
        "prompt": prompt,
        "completions": [[{"role": "assistant", "content": answer}] for answer in answers],
        "rewards": rewards,
        **metadata,
    }
    return sft, grpo


def _distinct_prompt_runs(table: ReplayTable, item: Item) -> list[RunRecord]:
    """The runs of ``item``'s start cell in repeat order, less each run whose messages repeat an earlier run's: two
    runs that failed alike show one prompt, and offline GRPO would score two rows of one prompt as two groups."""
    runs: dict[str, RunRecord] = {}
    for run in start_runs(table, item):
        runs.setdefault(json.dumps(build_messages(table, item, run)), run)
    return list(runs.values())


def build_training_rows(
    table: ReplayTable, split: ScenarioSplit, count: int, seed: int
) -> tuple[list[Row], list[Row]]:
    """The SFT rows and the offline GRPO rows of ``split``'s train scenarios, one of each per item and per distinct
    prompt the runs of its start cell show, in item order and then repeat order. Raises when the train scenarios hold
    no item."""
    rows = [
        build_rows(table, split, item, run, count, seed)
        for item in build_items(table, scenario_ids=split.train)
        for run in _distinct_prompt_runs(table, item)
    ]
    if not rows:
        raise ValueError(f"the train scenarios {list(split.train)} hold no item: every configuration ran successfully")
    return [sft for sft, _ in rows], [grpo for _, grpo in rows]


def build_row_summary(table: ReplayTable, sft_rows: Sequence[Row], grpo_rows: Sequence[Row]) -> dict[str, object]:
    """The rows per job template, the share of SFT rows whose target escalates, and the spread of the GRPO rewards:
    over every candidate, and of each row's range."""
    escalation = table.space.format_action(Escalate())
    escalating = sum(row["messages"][-1]["content"] == escalation for row in sft_rows)
    jobs = Counter(table.require_scenario(row["scenario_id"]).job for row in sft_rows)
    rewards = [reward for row in grpo_rows for reward in row["rewards"]]
    ranges = [max(row["rewards"]) - min(row["rewards"]) for row in grpo_rows]
    return {
        "rows": len(sft_rows),
        "rows_per_job": dict(sorted(jobs.items())),
        "escalation_target_share": escalating / len(sft_rows),
        "reward": {"min": min(rewards), "mean": statistics.fmean(rewards), "max": max(rewards)},
        "row_reward_range": {"min": min(ranges), "mean": statistics.fmean(ranges)},
    }


def save_rows(rows: Sequence[Row], path: Path) -> None:
    """Write ``rows`` to ``path`` as JSON lines; refuses to replace a file."""
    with path.open("x", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, help=TABLE_HELP)
    parser.add_argument("--split", type=Path, required=True, help="The scenario split's JSON file.")
    parser.add_argument(
        "--output_dir", type=Path, required=True, help=f"Directory to write {SFT_FILE} and {GRPO_FILE} to."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DRAW_SEED,
        help="Seed of the GRPO rows' draws from the grid (default: %(default)s).",
    )
    parser.add_argument(
        "--candidates", type=int, default=CANDIDATES, help="Candidate completions per GRPO row (default: %(default)s)."
    )
    options = parser.parse_args(argv)
    if options.candidates < 2:
        parser.error(f"--candidates {options.candidates}: a GRPO row compares at least two completions")
    paths = [options.output_dir / name for name in (SFT_FILE, GRPO_FILE)]
    if existing := [str(path) for path in paths if path.exists()]:
        parser.error(f"{existing} exist: write the training data to a directory that holds neither file")
    table = load_replay_table(resolve_table_dir(options.table))
    sft_rows, grpo_rows = build_training_rows(
        table, load_scenario_split(options.split, table), options.candidates, options.seed
    )
    options.output_dir.mkdir(parents=True, exist_ok=True)
    for rows, path in zip((sft_rows, grpo_rows), paths, strict=True):
        save_rows(rows, path)
    print(json.dumps(build_row_summary(table, sft_rows, grpo_rows)))


if __name__ == "__main__":
    main()
