"""Spark recovery prompt overlap: a held-out prompt counts at the narrowest kind it meets, exact when a training prompt
reads the same, differing in metric values alone when only those values, numbers or text, set it apart, and in failure
numbers and metric values alone when its failure text's numbers do too; a changed metric name, configuration, word of
the error or job description makes it distinct; each count says how many share a twin's target answer; runs that read
alike show one prompt, both prompt counts are per item, and the command reads the published table when given none."""

import json

import pytest

from scripts.environments.spark_recovery.prompt_overlap import (
    METRICS_HEADING,
    build_overlap_report,
    build_prompts,
    main,
)
from scripts.environments.spark_recovery.replay_table import ReplayTable, RunRecord, Scenario, save_replay_table
from scripts.environments.spark_recovery.scenario_split import ScenarioSplit
from tests.cpu.environments.spark_recovery_hub import patch_table_download
from tests.cpu.environments.spark_recovery_tables import SMALL_SPACE, config

JOIN = "Joins the orders table with the customers table."
SCAN = "Scans the orders table."
CELLS = [(memory, partitions) for memory in ("512m", "1g", "2g") for partitions in ("4", "200")]
PEAK = {"peak_memory_mib": 400}
SUMMARY = "boom"


def _failed(scenario_id, cell, repeat=0, summary=SUMMARY, metrics=PEAK) -> RunRecord:
    return RunRecord(scenario_id, config(*cell), repeat, "failed", 30.0, "SparkException", summary, dict(metrics))


def _one_failing_cell(scenario_id, metrics=PEAK, summary=SUMMARY) -> list[RunRecord]:
    """A failed run of 512m/4 and a 10 s success of every other cell: one item per budget, each starting from 512m/4
    and answering 512m/200."""
    successes = [RunRecord(scenario_id, config(*cell), 0, "success", 10.0, None, None, {}) for cell in CELLS[1:]]
    return [_failed(scenario_id, CELLS[0], summary=summary, metrics=metrics), *successes]


def _table() -> ReplayTable:
    """Train scenario t fails alike at every cell but 2g/200, which succeeds: its 11 items escalate under 512m and
    1g and answer 2g/200 under 2g. Held-out h shares t's description and fails at every cell, so it escalates at
    every budget; held-out s is another job template."""
    train = [_failed("t", cell) for cell in CELLS[:-1]]
    train.append(RunRecord("t", config("2g", "200"), 0, "success", 10.0, None, None, {}))
    heldout = [
        # Reads as t's 512m/4 at each of its three budgets; the second run reads as the first.
        _failed("h", ("512m", "4")),
        _failed("h", ("512m", "4"), repeat=1),
        # Another value of the same metric, at three budgets.
        _failed("h", ("512m", "200"), metrics={"peak_memory_mib": 450}),
        # Another metric, and another error summary: distinct at two budgets each.
        _failed("h", ("1g", "4"), metrics={"spill_mib": 400}),
        _failed("h", ("1g", "200"), summary="other"),
        # Reads as t's 2g/4 at its one budget, and a second run differs from it in the metric's value.
        _failed("h", ("2g", "4")),
        _failed("h", ("2g", "4"), repeat=1, metrics={"peak_memory_mib": 999}),
        # A start cell t never starts from, since it succeeded there.
        _failed("h", ("2g", "200")),
    ]
    other = [_failed("s", cell) for cell in CELLS]
    scenarios = [Scenario("t", "join", JOIN, {}), Scenario("h", "join", JOIN, {}), Scenario("s", "scan", SCAN, {})]
    return ReplayTable(SMALL_SPACE, scenarios, train + heldout + other)


SPLIT = ScenarioSplit(train=("t",), heldout=("h", "s"))
# h's exact prompts: 512m/4 under 512m, 1g and 2g, and 2g/4 under 2g. t escalates under 512m and 1g alone, as h does.
JOIN_OVERLAP = {
    "heldout_prompts": 13,
    "exact": {"prompts": 4, "same_answer": 2},
    "differs_in_metric_values_alone": {"prompts": 4, "same_answer": 2},
    "differs_in_failure_numbers_and_metric_values_alone": {"prompts": 0, "same_answer": 0},
}
SCAN_OVERLAP = {
    "heldout_prompts": 12,
    "exact": {"prompts": 0, "same_answer": 0},
    "differs_in_metric_values_alone": {"prompts": 0, "same_answer": 0},
    "differs_in_failure_numbers_and_metric_values_alone": {"prompts": 0, "same_answer": 0},
}


def test_the_metrics_heading_is_the_line_that_opens_the_metrics_a_user_message_ends_with():
    assert METRICS_HEADING == "Runtime metrics:\n"
    table = _table()
    for prompt in build_prompts(table, {"t", "h"}):
        assert prompt.text.count(METRICS_HEADING) == 1
        assert prompt.frame.endswith(METRICS_HEADING + ("peak_memory_mib" if "peak" in prompt.text else "spill_mib"))
        assert "400" not in prompt.frame.rpartition(METRICS_HEADING)[2]


def test_the_masked_frame_is_the_frame_with_the_numbers_of_its_failure_text_alone_replaced_by_0():
    """The job description, the configuration, each budget and the metric name hold numbers too, which stay; the job
    description also holds the failure heading, ahead of the failure text's own."""
    description = "Reruns 2 joins.\nWhat went wrong:\nthe 2 joins failed 3 times."
    summary = "Task 3 in stage 5.0 failed 4 times"
    runs = _one_failing_cell("t", metrics={"p99_task_ms": 80}, summary=summary)
    prompts = build_prompts(ReplayTable(SMALL_SPACE, [Scenario("t", "join", description, {})], runs), {"t"})
    assert len(prompts) == 3
    for prompt in prompts:
        assert f"Error summary: {summary}\n" in prompt.frame
        assert prompt.masked_frame == prompt.frame.replace(summary, "Task 0 in stage 0 failed 0 times")


def test_runs_that_read_alike_show_one_prompt_and_a_run_that_reads_otherwise_shows_another():
    prompts = build_prompts(_table(), {"h"})
    assert len(prompts) == 13
    assert len({prompt.text for prompt in prompts}) == 13
    assert sum("peak_memory_mib: 999" in prompt.text for prompt in prompts) == 1


def test_a_heldout_prompt_is_exact_or_differs_in_metric_values_alone_or_is_distinct():
    report = build_overlap_report(_table(), SPLIT)
    assert report == {
        "train_prompts": 11,
        **JOIN_OVERLAP,
        "heldout_prompts": 25,
        "per_job": {"join": JOIN_OVERLAP, "scan": SCAN_OVERLAP},
    }


def test_a_heldout_prompt_differing_only_in_a_text_metric_value_differs_in_metric_values_alone():
    """Only the value of the failed stage, a text metric, sets h's three prompts apart from t's."""
    runs = _one_failing_cell("t", {"failed_stage": "result stage, 4 tasks"})
    runs += _one_failing_cell("h", {"failed_stage": "shuffle stage, 200 tasks"})
    table = ReplayTable(SMALL_SPACE, [Scenario("t", "join", JOIN, {}), Scenario("h", "join", JOIN, {})], runs)
    overlap = {
        "heldout_prompts": 3,
        "exact": {"prompts": 0, "same_answer": 0},
        "differs_in_metric_values_alone": {"prompts": 3, "same_answer": 3},
        "differs_in_failure_numbers_and_metric_values_alone": {"prompts": 0, "same_answer": 0},
    }
    report = build_overlap_report(table, ScenarioSplit(train=("t",), heldout=("h",)))
    assert report == {"train_prompts": 3, **overlap, "per_job": {"join": overlap}}


def test_a_heldout_prompt_differing_in_error_summary_numbers_differs_in_failure_numbers_and_metric_values_alone():
    """h's three prompts differ from t's in the numbers of the error summary alone, a decimal against an integer, and
    share t's answer. k fails at every cell, so it escalates where t answers 512m/200: its three prompts from 512m/4
    differ from t's in the metric's value as well, and its nine others start from cells t never starts from."""
    decimal = "Task 3 in stage 5.0 failed 4 times"
    runs = _one_failing_cell("t", summary="Task 12 in stage 7 failed 1 times")
    runs += _one_failing_cell("h", summary=decimal)
    runs += [_failed("k", cell, summary=decimal, metrics={"peak_memory_mib": 450}) for cell in CELLS]
    scenarios = [Scenario(scenario_id, "join", JOIN, {}) for scenario_id in ("t", "h", "k")]
    table = ReplayTable(SMALL_SPACE, scenarios, runs)
    overlap = {
        "heldout_prompts": 15,
        "exact": {"prompts": 0, "same_answer": 0},
        "differs_in_metric_values_alone": {"prompts": 0, "same_answer": 0},
        "differs_in_failure_numbers_and_metric_values_alone": {"prompts": 6, "same_answer": 3},
    }
    report = build_overlap_report(table, ScenarioSplit(train=("t",), heldout=("h", "k")))
    assert report == {"train_prompts": 3, **overlap, "per_job": {"join": overlap}}


def test_both_prompt_counts_are_per_item_so_a_prompt_two_items_show_counts_twice():
    """Train t and u, and held-out h and k, read alike at each budget: each pair shows 6 prompts of 3 texts, and every
    held-out prompt is exact, with the same answer."""
    ids = ("t", "u", "h", "k")
    runs = [run for scenario_id in ids for run in _one_failing_cell(scenario_id)]
    table = ReplayTable(SMALL_SPACE, [Scenario(scenario_id, "join", JOIN, {}) for scenario_id in ids], runs)
    assert len({prompt.text for prompt in build_prompts(table, {"t", "u"})}) == 3
    overlap = {
        "heldout_prompts": 6,
        "exact": {"prompts": 6, "same_answer": 6},
        "differs_in_metric_values_alone": {"prompts": 0, "same_answer": 0},
        "differs_in_failure_numbers_and_metric_values_alone": {"prompts": 0, "same_answer": 0},
    }
    report = build_overlap_report(table, ScenarioSplit(train=("t", "u"), heldout=("h", "k")))
    assert report == {"train_prompts": 6, **overlap, "per_job": {"join": overlap}}


def test_a_split_holding_out_another_job_template_alone_overlaps_nowhere():
    report = build_overlap_report(_table(), ScenarioSplit(train=("t",), heldout=("s",)))
    assert report == {"train_prompts": 11, **SCAN_OVERLAP, "per_job": {"scan": SCAN_OVERLAP}}


def test_the_command_prints_the_report_of_a_saved_table_and_split(tmp_path, capsys):
    save_replay_table(_table(), tmp_path / "table")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["t"], "heldout": ["h", "s"]}), encoding="utf-8")
    main(["--table", str(tmp_path / "table"), "--split", str(split)])
    assert json.loads(capsys.readouterr().out) == build_overlap_report(_table(), SPLIT)


def test_with_no_table_the_command_prints_the_same_report_from_the_published_one(tmp_path, monkeypatch, capsys):
    """The download serves the snapshot whose table folder the first run names."""
    snapshot, split = tmp_path / "snapshot", tmp_path / "split.json"
    save_replay_table(_table(), snapshot / "table")
    split.write_text(json.dumps({"train": ["t"], "heldout": ["h", "s"]}), encoding="utf-8")
    download = patch_table_download(monkeypatch, snapshot)
    main(["--table", str(snapshot / "table"), "--split", str(split)])
    given = capsys.readouterr().out
    assert not download.calls
    main(["--split", str(split)])
    assert capsys.readouterr().out == given
    assert len(download.calls) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
