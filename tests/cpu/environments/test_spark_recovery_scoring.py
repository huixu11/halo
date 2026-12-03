"""Spark recovery scoring: each outcome's score worked out by hand, a cell that succeeds in some repeats only scored by
its drawn run and its exact mean, which depends on the scenario and the budget only, and the summary's rates and
counts."""

from dataclasses import asdict

import pytest

from scripts.environments.spark_recovery.action_space import Escalate, Invalid, Reconfigure, configuration_key
from scripts.environments.spark_recovery.items import Item
from scripts.environments.spark_recovery.replay_table import ReplayTable, draw_key
from scripts.environments.spark_recovery.scoring import (
    Score,
    build_summary,
    expected_score,
    expected_score_at_budget,
    score_answer,
)
from tests.cpu.environments.spark_recovery_tables import SMALL_SPACE, build_runs, config, scenario

SOLVABLE = build_runs(
    "s",
    {
        ("512m", "4"): [("failed", 30.0), ("failed", 32.0)],
        ("512m", "200"): [("success", 12.5)],
        ("1g", "4"): [("timeout", 600.0)],
        ("1g", "200"): [("success", 10.0)],
        ("2g", "4"): [("failed", 30.0)],
        ("2g", "200"): [("success", 8.0), ("failed", 30.0), ("success", 10.0)],
    },
)
# Nothing within 512m succeeds; 1g/200 does.
STUCK = build_runs(
    "u",
    {
        **{(memory, partitions): [("failed", 30.0)] for memory in ("512m", "1g", "2g") for partitions in ("4", "200")},
        ("1g", "200"): [("success", 10.0)],
    },
)
TABLE = ReplayTable(SMALL_SPACE, [scenario("s"), scenario("u")], SOLVABLE + STUCK)
START = config("512m", "4")
FIXABLE = Item("s", START, "1g")
UNFIXABLE = Item("u", START, "512m")
ESCALATE = '{"action": "escalate"}'


def _answer(memory: str, partitions: str) -> str:
    return SMALL_SPACE.format_action(Reconfigure(config(memory, partitions)))


@pytest.mark.parametrize(
    ("item", "answer", "expected"),
    [
        (FIXABLE, _answer("512m", "200"), Score(10.0 / 12.5, "fixed", True)),
        (FIXABLE, _answer("1g", "200"), Score(1.0, "fixed", True)),
        (FIXABLE, _answer("1g", "4"), Score(0.0, "not_fixed", True)),
        (FIXABLE, _answer("2g", "200"), Score(0.0, "over_budget", True)),
        (FIXABLE, "Reasoning first. " + ESCALATE, Score(0.0, "escalated", True)),
        (FIXABLE, "Raise spark.executor.memory to 2g.", Score(0.0, "invalid", True)),
        (UNFIXABLE, ESCALATE, Score(1.0, "escalated", False)),
        (UNFIXABLE, _answer("512m", "200"), Score(0.0, "not_fixed", False)),
        (UNFIXABLE, _answer("1g", "200"), Score(0.0, "over_budget", False)),
        (UNFIXABLE, '{"spark.executor.memory": "512m"}', Score(0.0, "invalid", False)),
    ],
    ids=[
        "best-10s-over-chosen-12.5s",
        "the-fastest-success",
        "a-timeout",
        "over-budget-though-it-succeeds",
        "escalating-a-fixable-item",
        "no-json",
        "escalating-an-unfixable-item",
        "configuring-an-unfixable-item",
        "over-budget-on-an-unfixable-item",
        "a-missing-parameter",
    ],
)
def test_each_outcome_scores_as_worked_out_by_hand(item, answer, expected):
    assert [score_answer(TABLE, item, answer, seed) for seed in range(3)] == [expected] * 3


def test_a_cell_that_succeeds_in_some_repeats_scores_its_drawn_run_and_its_exact_mean():
    """At 2g the best is 8.0 s, so 2g/200's repeats score 8/8, 0 and 8/10."""
    item, chosen = Item("s", START, "2g"), config("2g", "200")
    by_repeat = {0: Score(1.0, "fixed", True), 1: Score(0.0, "not_fixed", True), 2: Score(0.8, "fixed", True)}
    scores = []
    for seed in range(30):
        drawn = TABLE.sample_run("s", chosen, draw_key(seed, item.item_id, configuration_key(chosen)))
        scores.append(score_answer(TABLE, item, _answer("2g", "200"), seed))
        assert scores[-1] == by_repeat[drawn.repeat]
    assert {score.score for score in scores} == {1.0, 0.0, 0.8}, "the seed draws every repeat"
    assert expected_score(TABLE, item, Reconfigure(chosen)) == pytest.approx((1.0 + 0.0 + 0.8) / 3)
    assert expected_score(TABLE, item, Reconfigure(config("1g", "200"))) == pytest.approx(0.8)


def test_the_expected_score_of_an_action_no_run_decides_is_the_rules_score():
    assert expected_score(TABLE, UNFIXABLE, Escalate()) == 1.0
    assert expected_score(TABLE, FIXABLE, Escalate()) == 0.0
    assert expected_score(TABLE, FIXABLE, Invalid("the answer holds no JSON object")) == 0.0
    assert expected_score(TABLE, FIXABLE, Reconfigure(config("2g", "200"))) == 0.0
    assert expected_score(TABLE, UNFIXABLE, Reconfigure(config("512m", "200"))) == 0.0
    with pytest.raises(ValueError, match="is not one of"):
        expected_score(TABLE, FIXABLE, Reconfigure(config("4g", "200")))


def test_the_expected_score_depends_on_the_scenario_and_the_budget_only():
    """2g/200 at 2g averages 8/8, 0 and 8/10 whichever configuration an item of scenario s starts from; escalating
    scenario u pays at 512m, where nothing succeeds, and not at 1g."""
    chosen = Reconfigure(config("2g", "200"))
    assert expected_score_at_budget(TABLE, "s", "2g", chosen) == pytest.approx(0.6)
    starts = [config("512m", "4"), config("1g", "4"), config("2g", "4")]
    assert [expected_score(TABLE, Item("s", start, "2g"), chosen) for start in starts] == [
        expected_score_at_budget(TABLE, "s", "2g", chosen)
    ] * 3
    assert [expected_score_at_budget(TABLE, "u", budget, Escalate()) for budget in ("512m", "1g")] == [1.0, 0.0]


def test_the_summary_rates_and_counts():
    scores = [
        Score(0.8, "fixed", True),
        Score(1.0, "fixed", True),
        Score(0.0, "not_fixed", True),
        Score(0.0, "escalated", True),
        Score(0.0, "invalid", True),
        Score(0.0, "over_budget", True),
        Score(1.0, "escalated", False),
        Score(0.0, "over_budget", False),
        Score(0.0, "not_fixed", False),
        Score(0.0, "invalid", False),
    ]
    assert asdict(build_summary(scores)) == {
        "items": 10,
        "fixable": 6,
        "mean_score": pytest.approx(2.8 / 10),
        "repair_rate": 2 / 6,
        "invalid_rate": 2 / 10,
        "budget_violation_rate": 2 / 10,
        "fixable_fixed": 2,
        "fixable_escalated": 1,
        "unfixable_escalated": 1,
        "unfixable_configured": 2,
    }


def test_a_summary_with_no_fixable_item_has_no_repair_rate_and_one_of_no_items_raises():
    summary = build_summary([Score(1.0, "escalated", False), Score(0.0, "not_fixed", False)])
    assert (summary.repair_rate, summary.mean_score, summary.unfixable_configured) == (None, 0.5, 1)
    with pytest.raises(ValueError, match="no scores to summarize"):
        build_summary([])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
