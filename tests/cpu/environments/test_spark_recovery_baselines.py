"""Spark recovery baselines on a table where raising memory is the wrong fix and one where the right setting depends on
the budget: each policy's mean score worked out by hand, the oracle's actions, the fixed configuration and the budget
rule fitted on training items, each scored once per scenario and budget, and the entry point's lines on a draw of the
held-out pool, the same with no table given, from the published one."""

import json
import os
import random
import statistics
import subprocess
import sys
from collections import Counter
from functools import partial

import pytest

from scripts.environments.spark_recovery import baselines
from scripts.environments.spark_recovery.action_space import Escalate, Reconfigure
from scripts.environments.spark_recovery.baselines import (
    best_budget_setting,
    best_fixed_configuration,
    escalate_answer,
    evaluate_policy,
    fitted_answer,
    main,
    memory_max_answer,
    oracle_action,
    oracle_answer,
)
from scripts.environments.spark_recovery.evaluation import ITEMS_PER_DRAW, REPORTED_DRAW, heldout_draw
from scripts.environments.spark_recovery.items import Item, build_items
from scripts.environments.spark_recovery.prompts import shown_run
from scripts.environments.spark_recovery.replay_table import ReplayTable, save_replay_table
from scripts.environments.spark_recovery.scenario_split import ScenarioSplit
from scripts.environments.spark_recovery.scoring import expected_score, expected_score_at_budget
from tests.common.repo import REPO_ROOT
from tests.cpu.environments.spark_recovery_hub import patch_table_download
from tests.cpu.environments.spark_recovery_tables import PARTITIONS, SMALL_SPACE, build_runs, config, scenario

SCRIPT = REPO_ROOT / "scripts/environments/spark_recovery/baselines.py"
MEMORIES = ("512m", "1g", "2g")
# The join fails on 4 shuffle partitions at any memory and succeeds on 200, faster with more memory.
JOIN = build_runs(
    "join-1",
    {
        **{(memory, "4"): [("failed", 30.0), ("failed", 31.0)] for memory in MEMORIES},
        ("512m", "200"): [("success", 20.0)] * 2,
        ("1g", "200"): [("success", 10.0)] * 2,
        ("2g", "200"): [("success", 8.0)] * 2,
    },
)
# The collect fails everywhere: no budget fixes it.
COLLECT = build_runs("collect-1", {(memory, p): [("failed", 50.0)] * 2 for memory in MEMORIES for p in ("4", "200")})
SCENARIOS = [scenario("join-1", job="join"), scenario("collect-1", job="collect")]
TABLE = ReplayTable(SMALL_SPACE, SCENARIOS, JOIN + COLLECT)
ITEMS = build_items(TABLE)
JOIN_ITEMS = build_items(TABLE, scenario_ids={"join-1"})
COLLECT_ITEMS = build_items(TABLE, scenario_ids={"collect-1"})
# Four partitions fail at 512m and run fastest above it: which setting is right depends on the budget.
TRADE = ReplayTable(
    SMALL_SPACE,
    [scenario("trade-1", job="trade")],
    build_runs(
        "trade-1",
        {
            ("512m", "4"): [("failed", 12.0)],
            ("512m", "200"): [("success", 30.0)],
            ("1g", "4"): [("success", 10.0)],
            ("1g", "200"): [("success", 20.0)],
            ("2g", "4"): [("success", 8.0)],
            ("2g", "200"): [("success", 10.0)],
        },
    ),
)
# The spill runs on 4 shuffle partitions in 10 s at any memory and fails on 200.
SPILL = build_runs(
    "spill-1",
    {
        **{(memory, "4"): [("success", 10.0)] for memory in MEMORIES},
        **{(memory, "200"): [("failed", 40.0)] for memory in MEMORIES},
    },
)
# The join trains, the collect is held out and the spill reserved.
SPLIT = ScenarioSplit(train=("join-1",), heldout=("collect-1",))


def test_the_table_holds_six_fixable_join_items_and_twelve_unfixable_collect_items():
    assert [(item.scenario_id, item.budget) for item in ITEMS] == [
        ("join-1", "512m"),
        *[("join-1", "1g")] * 2,
        *[("join-1", "2g")] * 3,
        *[("collect-1", "512m")] * 2,
        *[("collect-1", "1g")] * 4,
        *[("collect-1", "2g")] * 6,
    ]


@pytest.mark.parametrize(
    ("policy", "mean_score", "fixable_fixed", "budget_violations"),
    [
        (memory_max_answer, 0.0, 0, 0),
        (escalate_answer, 12 / 18, 0, 0),
        (partial(fitted_answer, config("1g", "200")), (2 * 10 / 10 + 3 * 8 / 10) / 18, 5, 3),
        (partial(fitted_answer, {PARTITIONS: "200"}), 6 / 18, 6, 0),
        (oracle_answer, 1.0, 6, 0),
    ],
    ids=["memory-max", "always-escalate", "fixed-1g-200", "budget-rule-200", "oracle"],
)
def test_each_baselines_mean_score_is_worked_out_by_hand(policy, mean_score, fixable_fixed, budget_violations):
    """Memory-max keeps 4 partitions, so every join run it replays fails; 1g/200 is over the 512m budget and scores
    10/10 at 1g and 8/10 at 2g; the budget rule's 200 partitions at each item's budget run every join item at its
    fastest; the oracle fixes every join item at its fastest and escalates every collect item."""
    for seed in (0, 1):
        summary = evaluate_policy(TABLE, ITEMS, policy, seed)
        assert summary.mean_score == pytest.approx(mean_score)
        assert (summary.fixable, summary.fixable_fixed, summary.budget_violation_rate) == (
            6,
            fixable_fixed,
            budget_violations / 18,
        )


def test_memory_max_raises_memory_to_the_budget_and_keeps_the_rest_of_the_start():
    join_item = Item("join-1", config("512m", "4"), "2g")
    assert memory_max_answer(TABLE, join_item, shown_run(TABLE, join_item, 0)) == SMALL_SPACE.format_action(
        Reconfigure(config("2g", "4"))
    )


def test_the_oracle_fixes_each_join_item_at_its_fastest_and_escalates_each_collect_item():
    actions = {(item.scenario_id, item.budget): oracle_action(TABLE, item.scenario_id, item.budget) for item in ITEMS}
    assert actions == {
        ("join-1", "512m"): Reconfigure(config("512m", "200")),
        ("join-1", "1g"): Reconfigure(config("1g", "200")),
        ("join-1", "2g"): Reconfigure(config("2g", "200")),
        ("collect-1", "512m"): Escalate(),
        ("collect-1", "1g"): Escalate(),
        ("collect-1", "2g"): Escalate(),
    }


def test_the_fixed_configuration_is_the_best_mean_over_the_training_items():
    """Over the join items 1g/200 sums 0 + 2 * 10/10 + 3 * 8/10 = 4.4, beating 512m/200 (1 + 2 * 0.5 + 3 * 0.4 = 3.2)
    and 2g/200 (3); over the collect items every configuration scores 0, and the first in grid order wins."""
    assert best_fixed_configuration(TABLE, JOIN_ITEMS) == config("1g", "200")
    assert best_fixed_configuration(TABLE, ITEMS) == config("1g", "200")
    assert best_fixed_configuration(TABLE, COLLECT_ITEMS) == config("512m", "4")
    with pytest.raises(ValueError, match="no items to fit a baseline on"):
        best_fixed_configuration(TABLE, [])


def test_the_budget_rule_is_the_best_setting_with_the_memory_at_each_items_budget():
    """On the join items 200 partitions run every item at its fastest; on the collect items both settings score 0, and
    the first in grid order wins."""
    assert best_budget_setting(TABLE, JOIN_ITEMS) == {PARTITIONS: "200"}
    assert best_budget_setting(TABLE, ITEMS) == {PARTITIONS: "200"}
    assert best_budget_setting(TABLE, COLLECT_ITEMS) == {PARTITIONS: "4"}
    with pytest.raises(ValueError, match="no items to fit a baseline on"):
        best_budget_setting(TABLE, [])


def test_the_budget_rule_moves_one_setting_to_each_budget_where_a_fixed_configuration_cannot():
    """The three items start from 512m/4. At each item's budget 200 partitions score 30/30, 10/20 and 8/10, 2.3 in all,
    over 4 partitions' 0 + 1 + 1; the best fixed configuration, 1g/4, scores 0 (over the 512m budget) + 1 + 8/10."""
    items = build_items(TRADE)
    assert [(item.budget, item.start_config) for item in items] == [
        (memory, config("512m", "4")) for memory in MEMORIES
    ]
    assert best_budget_setting(TRADE, items) == {PARTITIONS: "200"}
    assert best_fixed_configuration(TRADE, items) == config("1g", "4")
    answers = [fitted_answer({PARTITIONS: "200"}, TRADE, item, shown_run(TRADE, item, 0)) for item in items]
    assert answers == [SMALL_SPACE.format_action(Reconfigure(config(memory, "200"))) for memory in MEMORIES]
    rule = evaluate_policy(TRADE, items, partial(fitted_answer, {PARTITIONS: "200"}), seed=0)
    fixed = evaluate_policy(TRADE, items, partial(fitted_answer, config("1g", "4")), seed=0)
    assert rule.mean_score == pytest.approx(2.3 / 3)
    assert fixed.mean_score == pytest.approx(1.8 / 3)


def _per_item_best_configuration(table: ReplayTable, items: list[Item]) -> dict[str, str]:
    """The fit worked out the straightforward way: every configuration scored on every item."""
    return max(
        table.space.configurations(),
        key=lambda configuration: statistics.fmean(
            expected_score(table, item, Reconfigure(configuration)) for item in items
        ),
    )


def _per_item_best_setting(table: ReplayTable, items: list[Item]) -> dict[str, str]:
    """The budget rule's fit worked out the straightforward way: every partition count scored on every item at its
    budget."""
    return max(
        ({PARTITIONS: partitions} for partitions in table.space.parameters[PARTITIONS]),
        key=lambda setting: statistics.fmean(
            expected_score(table, item, Reconfigure(config(item.budget, setting[PARTITIONS]))) for item in items
        ),
    )


def test_the_fit_by_scenario_and_budget_picks_what_scoring_every_item_picks():
    """The (scenario, budget) groups hold 1, 2 and 3 join items and 2, 4 and 6 collect items. Counting each group once
    would pick 512m/200 on the join items (1.9/3 over 1.8/3 for 1g/200), and the collect items tie at 0."""
    subsets = [ITEMS, JOIN_ITEMS, COLLECT_ITEMS]
    subsets += [random.Random(seed).sample(ITEMS, count) for seed in range(4) for count in range(1, len(ITEMS) + 1)]
    for subset in subsets:
        assert best_fixed_configuration(TABLE, subset) == _per_item_best_configuration(TABLE, subset)
        assert best_budget_setting(TABLE, subset) == _per_item_best_setting(TABLE, subset)
    trade_items = build_items(TRADE)
    for count in range(1, len(trade_items) + 1):
        subset = trade_items[:count]
        assert best_fixed_configuration(TRADE, subset) == _per_item_best_configuration(TRADE, subset)
        assert best_budget_setting(TRADE, subset) == _per_item_best_setting(TRADE, subset)


def test_the_fits_and_the_oracle_score_each_action_once_per_scenario_and_budget(monkeypatch):
    """The 18 items fall in 6 (scenario, budget) groups: the fixed configuration's fit scores its 6 configurations on
    each group, the budget rule's its 2 settings and the oracle its 7 actions, escalation included, where scoring every
    item would take 3 times as many."""
    scored = []

    def counted(table, scenario_id, budget, action):
        scored.append((scenario_id, budget))
        return expected_score_at_budget(table, scenario_id, budget, action)

    monkeypatch.setattr(baselines, "expected_score_at_budget", counted)
    groups = {(item.scenario_id, item.budget) for item in ITEMS}
    table = ReplayTable(SMALL_SPACE, SCENARIOS, JOIN + COLLECT)  # one the oracle has not cached yet
    best_fixed_configuration(table, ITEMS)
    assert Counter(scored) == dict.fromkeys(groups, 6)
    scored.clear()
    best_budget_setting(table, ITEMS)
    assert Counter(scored) == dict.fromkeys(groups, 2)
    scored.clear()
    evaluate_policy(table, ITEMS, oracle_answer, seed=0)
    assert Counter(scored) == dict.fromkeys(groups, 7)


def _saved_inputs(tmp_path) -> list[str]:
    """The flags naming TABLE's scenarios and the spill's, and SPLIT, saved under ``tmp_path``."""
    table = ReplayTable(SMALL_SPACE, [*SCENARIOS, scenario("spill-1", job="spill")], JOIN + COLLECT + SPILL)
    save_replay_table(table, tmp_path / "table")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": list(SPLIT.train), "heldout": list(SPLIT.heldout)}), encoding="utf-8")
    return ["--table", str(tmp_path / "table"), "--split", str(split)]


def test_the_entry_point_scores_each_baseline_on_a_draw_of_the_held_out_pool(tmp_path):
    """Draw 1 of 4 items holds the fifth to eighth collect items in the sha256 order of their ids, one at the 512m
    budget, which the fixed 1g/200 goes over while the budget rule's 200 partitions stay within every budget. Both fits
    read the train scenario's join items alone: a fit taking in the reserved spill's items, or one on the held-out
    collect's, would pick 4 partitions. The runs show no error and no metrics, so the runbook answers as memory-max
    does. The script runs on its own import path, as a user starts it."""
    assert [item.budget for item in heldout_draw(TABLE, SPLIT, 4, 1)] == ["1g", "512m", "2g", "2g"]
    command = [sys.executable, str(SCRIPT), *_saved_inputs(tmp_path), "--seed", "5", "--items", "4", "--draw", "1"]
    environment = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    result = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path, env=environment, check=False)
    assert result.returncode == 0, result.stderr
    unfixable = {"items": 4, "fixable": 0, "repair_rate": None, "invalid_rate": 0.0, "fixable_fixed": 0}
    configured = {**unfixable, "fixable_escalated": 0, "unfixable_escalated": 0, "unfixable_configured": 4}
    escalated = {**unfixable, "fixable_escalated": 0, "unfixable_escalated": 4, "unfixable_configured": 0}
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        {"baseline": "memory_max", **configured, "mean_score": 0.0, "budget_violation_rate": 0.0},
        {"baseline": "always_escalate", **escalated, "mean_score": 1.0, "budget_violation_rate": 0.0},
        {
            "baseline": "best_fixed_configuration",
            "configuration": config("1g", "200"),
            **configured,
            "mean_score": 0.0,
            "budget_violation_rate": 1 / 4,
        },
        {
            "baseline": "budget_rule",
            "setting": {PARTITIONS: "200"},
            **configured,
            "mean_score": 0.0,
            "budget_violation_rate": 0.0,
        },
        {"baseline": "runbook", **configured, "mean_score": 0.0, "budget_violation_rate": 0.0},
        {"baseline": "oracle", **escalated, "mean_score": 1.0, "budget_violation_rate": 0.0},
    ]


def test_the_entry_point_fits_both_baselines_on_every_item_of_the_train_scenarios(tmp_path, monkeypatch):
    """The held-out collect's items score 0 under every candidate and cannot move a fit, so only the items each fit is
    given show that none of them leak in."""
    fitted = []

    def recorded(fit):
        def fit_and_record(table, items):
            fitted.append(items)
            return fit(table, items)

        return fit_and_record

    monkeypatch.setattr(baselines, "best_fixed_configuration", recorded(best_fixed_configuration))
    monkeypatch.setattr(baselines, "best_budget_setting", recorded(best_budget_setting))
    main([*_saved_inputs(tmp_path), "--seed", "5", "--items", "4", "--draw", "1"])
    assert fitted == [JOIN_ITEMS, JOIN_ITEMS]


def test_the_entry_point_draws_from_the_held_out_pool_with_the_evals_defaults(tmp_path):
    """The held-out pool holds the 12 collect items, none of the join's or the spill's."""
    inputs = _saved_inputs(tmp_path)
    with pytest.raises(ValueError, match="the held-out pool holds 12 items, and draw 0 of 13 items needs 13"):
        main([*inputs, "--seed", "0", "--items", "13"])
    needed = (REPORTED_DRAW + 1) * ITEMS_PER_DRAW
    with pytest.raises(ValueError, match=f"and draw {REPORTED_DRAW} of {ITEMS_PER_DRAW} items needs {needed}:"):
        main([*inputs, "--seed", "0"])


def test_with_no_table_the_entry_point_prints_the_same_lines_from_the_published_one(tmp_path, monkeypatch, capsys):
    """The download serves the snapshot whose table folder the first run names."""
    snapshot = tmp_path / "snapshot"
    inputs = _saved_inputs(snapshot)
    assert inputs[:2] == ["--table", str(snapshot / "table")]
    download = patch_table_download(monkeypatch, snapshot)
    flags = ["--seed", "5", "--items", "4", "--draw", "1"]
    main([*inputs, *flags])
    given = capsys.readouterr().out
    assert len(given.splitlines()) == 6 and not download.calls
    main([*inputs[2:], *flags])
    assert capsys.readouterr().out == given
    assert len(download.calls) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
