"""Baseline policies for Spark recovery, each answering through the same parser and scorer as a model, and their
summaries on held-out job templates. Usage: ``python scripts/environments/spark_recovery/baselines.py --table <dir>
--heldout-jobs <job,job> --seed <n>`` prints one JSON line per baseline."""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/environments/spark_recovery/baselines.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.environments.spark_recovery.action_space import (  # noqa: E402
    CORES_PARAMETER,
    MEMORY_PARAMETER,
    Action,
    Escalate,
    Reconfigure,
)
from scripts.environments.spark_recovery.items import Item, build_items  # noqa: E402
from scripts.environments.spark_recovery.prompts import shown_run  # noqa: E402
from scripts.environments.spark_recovery.replay_table import ReplayTable, RunRecord, load_replay_table  # noqa: E402
from scripts.environments.spark_recovery.scoring import (  # noqa: E402
    Summary,
    build_summary,
    expected_score_at_budget,
    score_answer,
)

Policy = Callable[[ReplayTable, Item, RunRecord], str]


def memory_max_answer(table: ReplayTable, item: Item, shown: RunRecord) -> str:
    """The start configuration with executor memory at the budget and, where the action space has
    :data:`CORES_PARAMETER`, executor cores at their largest value."""
    configuration = {**item.start_config, MEMORY_PARAMETER: item.budget}
    if CORES_PARAMETER in table.space.parameters:
        configuration[CORES_PARAMETER] = max(table.space.parameters[CORES_PARAMETER], key=int)
    return table.space.format_action(Reconfigure(configuration))


def escalate_answer(table: ReplayTable, item: Item, shown: RunRecord) -> str:
    """Escalation, whatever the item."""
    return table.space.format_action(Escalate())


def _answer_at(candidate: Mapping[str, str], budget: str) -> Reconfigure:
    """The configuration a fitted baseline answers at ``budget``: ``candidate``, with the executor memory at the
    budget unless the candidate names its own."""
    return Reconfigure({MEMORY_PARAMETER: budget, **candidate})


def _mean_expected_score(
    table: ReplayTable, counts: Mapping[tuple[str, str], int], candidate: Mapping[str, str]
) -> float:
    """The mean expected score of ``candidate``'s answers over items counted by (scenario, budget), equal to the
    per-item mean to the last bit: each score is repeated once per item, and fsum rounds their exact sum once,
    whatever the order."""
    scores = (
        itertools.repeat(expected_score_at_budget(table, scenario_id, budget, _answer_at(candidate, budget)), count)
        for (scenario_id, budget), count in counts.items()
    )
    return statistics.fmean(list(itertools.chain.from_iterable(scores)))


def _best_candidate(table: ReplayTable, items: Sequence[Item], candidates: Sequence[dict[str, str]]) -> dict[str, str]:
    """The candidate whose answers score highest on average over ``items``, the first of ``candidates`` on a tie;
    raises on no items. Each answer is scored once per (scenario, budget) and weighted by its item count."""
    if not items:
        raise ValueError("no items to fit a baseline on")
    counts = Counter((item.scenario_id, item.budget) for item in items)
    return max(candidates, key=lambda candidate: _mean_expected_score(table, counts, candidate))


def best_fixed_configuration(table: ReplayTable, items: Sequence[Item]) -> dict[str, str]:
    """The configuration whose expected score, averaged over ``items``, is highest, the first in grid order on a tie;
    raises on no items."""
    return _best_candidate(table, items, table.space.configurations())


def best_budget_setting(table: ReplayTable, items: Sequence[Item]) -> dict[str, str]:
    """The setting of every parameter but the executor memory whose expected score, with the memory at each item's
    budget, averaged over ``items``, is highest, the first in grid order on a tie; raises on no items."""
    smallest = table.space.budgets[0]
    settings = [
        {name: value for name, value in configuration.items() if name != MEMORY_PARAMETER}
        for configuration in table.space.configurations()
        if configuration[MEMORY_PARAMETER] == smallest
    ]
    return _best_candidate(table, items, settings)


def fitted_answer(candidate: Mapping[str, str], table: ReplayTable, item: Item, shown: RunRecord) -> str:
    """The answer of a fitted baseline: ``candidate``, a configuration or a setting of every parameter but the executor
    memory, with the memory at ``item``'s budget when it names none. Bind it with ``functools.partial`` to get a
    policy."""
    return table.space.format_action(_answer_at(candidate, item.budget))


@functools.cache
def oracle_action(table: ReplayTable, scenario_id: str, budget: str) -> Action:
    """The action of highest :func:`expected_score_at_budget` for ``scenario_id`` at ``budget``, the first
    configuration in grid order on a tie: escalation when nothing within the budget succeeds, where every
    configuration scores 0. Cached per (table, scenario, budget), since every item there gets the same action."""
    actions = [*(Reconfigure(configuration) for configuration in table.space.configurations()), Escalate()]
    return max(actions, key=lambda action: expected_score_at_budget(table, scenario_id, budget, action))


def oracle_answer(table: ReplayTable, item: Item, shown: RunRecord) -> str:
    """The answer text of :func:`oracle_action` at ``item``'s scenario and budget."""
    return table.space.format_action(oracle_action(table, item.scenario_id, item.budget))


def evaluate_policy(table: ReplayTable, items: Sequence[Item], policy: Policy, seed: int) -> Summary:
    """The summary of ``policy``'s answers to ``items``, each shown the run a prompt shows for ``seed`` and scored
    with ``seed``."""
    return build_summary(
        [score_answer(table, item, policy(table, item, shown_run(table, item, seed)), seed) for item in items]
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True, help="the replay table's directory")
    parser.add_argument(
        "--heldout-jobs", required=True, help="comma-separated job templates to evaluate on; the others train"
    )
    parser.add_argument("--seed", type=int, required=True, help="seed of the shown and the replayed runs")
    options = parser.parse_args(argv)
    table = load_replay_table(options.table)
    heldout_jobs = set(options.heldout_jobs.split(","))
    heldout = build_items(table, heldout_jobs)
    train_jobs = {scenario.job for scenario in table.scenarios.values()} - heldout_jobs
    if not train_jobs:
        parser.error(
            f"--heldout-jobs {options.heldout_jobs} holds out every job template of the table: leave at least one "
            "to fit the baselines on"
        )
    train = build_items(table, train_jobs)
    fixed = best_fixed_configuration(table, train)
    setting = best_budget_setting(table, train)
    baselines: dict[str, tuple[Policy, dict[str, object]]] = {
        "memory_max": (memory_max_answer, {}),
        "always_escalate": (escalate_answer, {}),
        "best_fixed_configuration": (functools.partial(fitted_answer, fixed), {"configuration": fixed}),
        "budget_rule": (functools.partial(fitted_answer, setting), {"setting": setting}),
        "oracle": (oracle_answer, {}),
    }
    for name, (policy, details) in baselines.items():
        summary = evaluate_policy(table, heldout, policy, options.seed)
        print(json.dumps({"baseline": name, **details, **asdict(summary)}))


if __name__ == "__main__":
    main()
