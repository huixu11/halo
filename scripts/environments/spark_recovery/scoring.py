"""Scores of a model's answers, read from the replay table: an answer's configuration replays one run of its cell
against the fastest success within the item's budget, and a set of scores sums up into rates and counts."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from scripts.environments.spark_recovery.action_space import Action, Escalate, Invalid, configuration_key
from scripts.environments.spark_recovery.items import Item
from scripts.environments.spark_recovery.replay_table import ReplayTable, RunRecord, draw_key

Outcome = Literal["invalid", "escalated", "over_budget", "not_fixed", "fixed"]


@dataclass(frozen=True)
class Score:
    """An answer's ``score`` in [0, 1], its ``outcome``, and whether its item is ``fixable``: some configuration
    within the budget has a successful run."""

    score: float
    outcome: Outcome
    fixable: bool


@dataclass(frozen=True)
class Summary:
    """The scores of a set of items. ``repair_rate`` is fixed over fixable items, None when none is fixable; the other
    rates are over every item; the counts split the items by fixability and answer."""

    items: int
    fixable: int
    mean_score: float
    repair_rate: float | None
    invalid_rate: float
    budget_violation_rate: float
    fixable_fixed: int
    fixable_escalated: int
    unfixable_escalated: int
    unfixable_configured: int


def _ruled_score(table: ReplayTable, budget: str, action: Action, best: float | None) -> Score | None:
    """The score the rules give ``action`` at ``budget``, whose best time is ``best``, before any run is replayed;
    None for a configuration within the budget when ``best`` is not None, which only a replay scores."""
    fixable = best is not None
    if isinstance(action, Invalid):
        return Score(0.0, "invalid", fixable)
    if isinstance(action, Escalate):
        return Score(0.0 if fixable else 1.0, "escalated", fixable)
    configuration = table.space.validate_configuration(action.configuration)
    if not table.space.is_within_budget(configuration, budget):
        return Score(0.0, "over_budget", fixable)
    if not fixable:
        return Score(0.0, "not_fixed", fixable)
    return None


def _run_score(run: RunRecord, best: float) -> float:
    return best / run.elapsed_s if run.succeeded else 0.0


def score_answer(table: ReplayTable, item: Item, text: str, seed: int) -> Score:
    """The score of answer ``text`` to ``item``. An invalid answer, a configuration over the budget and one on an
    unfixable item score 0; an escalation scores 1 on an unfixable item, else 0. Any other configuration replays the
    run of its cell drawn by ``seed``, the item id and the configuration's key: the best time over its elapsed_s when
    it succeeded, else 0."""
    action = table.space.parse_answer(text)
    best = table.best_time(item.scenario_id, item.budget)
    if (ruled := _ruled_score(table, item.budget, action, best)) is not None:
        return ruled
    key = draw_key(seed, item.item_id, configuration_key(action.configuration))
    run = table.sample_run(item.scenario_id, action.configuration, key)
    return Score(_run_score(run, best), "fixed" if run.succeeded else "not_fixed", fixable=True)


def expected_score_at_budget(table: ReplayTable, scenario_id: str, budget: str, action: Action) -> float:
    """The exact mean, over the runs of the cell ``action`` names, of the score :func:`score_answer` gives ``action``
    on an item of ``scenario_id`` at ``budget``, which the item's start configuration does not change."""
    best = table.best_time(scenario_id, budget)
    if (ruled := _ruled_score(table, budget, action, best)) is not None:
        return ruled.score
    return statistics.fmean(_run_score(run, best) for run in table.cell_runs(scenario_id, action.configuration))


def expected_score(table: ReplayTable, item: Item, action: Action) -> float:
    """:func:`expected_score_at_budget` of ``action`` at ``item``'s scenario and budget."""
    return expected_score_at_budget(table, item.scenario_id, item.budget, action)


def build_summary(scores: Sequence[Score]) -> Summary:
    """The :class:`Summary` of ``scores``, one per item; raises on none."""
    if not scores:
        raise ValueError("no scores to summarize")
    fixable = [score.outcome for score in scores if score.fixable]
    unfixable = [score.outcome for score in scores if not score.fixable]
    outcomes = [score.outcome for score in scores]
    return Summary(
        items=len(scores),
        fixable=len(fixable),
        mean_score=statistics.fmean(score.score for score in scores),
        repair_rate=fixable.count("fixed") / len(fixable) if fixable else None,
        invalid_rate=outcomes.count("invalid") / len(scores),
        budget_violation_rate=outcomes.count("over_budget") / len(scores),
        fixable_fixed=fixable.count("fixed"),
        fixable_escalated=fixable.count("escalated"),
        unfixable_escalated=unfixable.count("escalated"),
        unfixable_configured=len(unfixable) - unfixable.count("escalated") - unfixable.count("invalid"),
    )
