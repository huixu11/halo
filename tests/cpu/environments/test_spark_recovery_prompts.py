"""Spark recovery prompts: the item's job, start configuration, budget and one failed run of its start cell, the grid's
allowed values and the answer format, and nothing of the scenario's id, its parameters or another run; the run a seed
shows is a sha256 draw of the seed and the item id, and runs that read alike show one prompt, the earlier repeat's."""

from dataclasses import replace

import pytest

from scripts.environments.spark_recovery.items import Item
from scripts.environments.spark_recovery.prompts import build_messages, distinct_prompt_runs, shown_run, start_runs
from scripts.environments.spark_recovery.replay_table import ReplayTable, RunRecord, Scenario, draw_key
from tests.cpu.environments.spark_recovery_tables import SMALL_SPACE, build_runs, config

SCENARIO = Scenario(
    "scenario-id-7731",
    "join",
    "A nightly job joins the orders table with the customers table on customer_id, then sums revenue per region.",
    {"scale": "scale-marker-5521", "skew": 0.918273},
)
START = config("512m", "4")
REPEATS = [
    RunRecord(
        SCENARIO.scenario_id,
        START,
        0,
        "failed",
        41.0,
        "org.apache.spark.memory.SparkOutOfMemoryError",
        "Unable to acquire 65536 bytes of memory, got 0",
        {"shuffle_spill_bytes": 4096, "peak_execution_memory": "380m", "failed_tasks": 7},
    ),
    RunRecord(
        SCENARIO.scenario_id,
        START,
        1,
        "failed",
        44.0,
        "org.apache.spark.SparkException",
        "Job aborted due to stage failure: task 3 in stage 2.0 failed 4 times",
        {"shuffle_spill_bytes": 9973, "gc_time_ms": 81234},
    ),
]
OTHER_CELLS = [
    RunRecord(SCENARIO.scenario_id, config("512m", "200"), 0, "success", 20.0, None, None, {"other_cell_ms": 31337}),
    RunRecord(SCENARIO.scenario_id, config("1g", "4"), 0, "failed", 9.0, "OtherCellError", "other cell broke", {}),
    *build_runs(
        SCENARIO.scenario_id,
        {
            ("1g", "200"): [("success", 10.0)],
            ("2g", "4"): [("timeout", 600.0), ("success", 70.0)],
            ("2g", "200"): [("success", 8.0)],
        },
    ),
]
TABLE = ReplayTable(SMALL_SPACE, [SCENARIO], REPEATS + OTHER_CELLS)
ITEM = Item(SCENARIO.scenario_id, START, "1g")


def _metric_lines(run: RunRecord) -> list[str]:
    return [f"{name}: {value}" for name, value in run.metrics.items()]


@pytest.mark.parametrize("run", REPEATS, ids=["repeat-0", "repeat-1"])
def test_the_prompt_holds_the_item_and_the_run_it_shows(run):
    system, user = build_messages(TABLE, ITEM, run)
    assert (system["role"], user["role"]) == ("system", "user")
    text = user["content"]
    assert SCENARIO.description in text
    assert 'configuration:\n{"spark.executor.memory": "512m", "spark.sql.shuffle.partitions": "4"}' in text
    assert "Executor memory budget: 1g" in text
    assert f"Error class: {run.error_class}\nError summary: {run.error_summary}" in text
    assert "Runtime metrics:\n" + "\n".join(_metric_lines(run)) in text, "in recorded order"
    text = system["content"]
    assert "spark.executor.memory: 512m, 1g, 2g\nspark.sql.shuffle.partitions: 4, 200" in text
    assert '{"spark.executor.memory": "...", "spark.sql.shuffle.partitions": "..."}' in text
    assert 'answer {"action": "escalate"} instead' in text


@pytest.mark.parametrize("run", REPEATS, ids=["repeat-0", "repeat-1"])
def test_the_prompt_holds_nothing_of_the_scenario_id_its_parameters_or_another_run(run):
    text = "\n".join(message["content"] for message in build_messages(TABLE, ITEM, run))
    (hidden,) = [other for other in REPEATS if other != run]
    leaks = [SCENARIO.scenario_id, "scale-marker-5521", "0.918273", hidden.error_class, hidden.error_summary]
    leaks += [line for line in _metric_lines(hidden) if line not in _metric_lines(run)]
    leaks += ["31337", "OtherCellError", "other cell broke"]
    assert [leak for leak in leaks if leak in text] == []


def test_a_seed_shows_the_start_cell_run_its_draw_key_samples():
    assert start_runs(TABLE, ITEM) == tuple(REPEATS)
    shown = [shown_run(TABLE, ITEM, seed) for seed in range(8)]
    assert shown == [TABLE.sample_run(ITEM.scenario_id, START, draw_key(seed, ITEM.item_id)) for seed in range(8)]
    assert {run.repeat for run in shown} == {0, 1}, "the seeds draw both repeats of the start cell"


def test_runs_that_read_alike_keep_the_earlier_repeat_alone_and_others_stay_in_repeat_order():
    """Repeat 2 differs from repeat 0 in its wall time alone, which no prompt shows, and the table lists it first;
    repeat 1 reads otherwise."""
    again = replace(REPEATS[0], repeat=2, elapsed_s=47.0)
    table = ReplayTable(SMALL_SPACE, [SCENARIO], [again, *REPEATS, *OTHER_CELLS])
    assert build_messages(table, ITEM, again) == build_messages(table, ITEM, REPEATS[0])
    assert distinct_prompt_runs(table, ITEM) == list(REPEATS)


@pytest.mark.parametrize(
    ("status", "said"),
    [
        ("timeout", "The job timed out: it did not finish within its time limit."),
        ("wrong_output", "The job finished, but its output was wrong."),
        ("failed", "The job failed."),
    ],
)
def test_the_failure_is_said_in_words_with_no_error_where_the_run_reported_none(status, said):
    runs = build_runs("s", {("512m", "4"): [(status, 60.0)], ("512m", "200"): [("success", 9.0)]})
    runs += build_runs("s", {(memory, p): [("failed", 5.0)] for memory in ("1g", "2g") for p in ("4", "200")})
    table = ReplayTable(SMALL_SPACE, [Scenario("s", "join", "A job.", {})], runs)
    user = build_messages(table, Item("s", START, "512m"), runs[0])[1]["content"]
    assert f"What went wrong:\n{said}\n\nRuntime metrics:\nnone recorded" in user


def test_a_prompt_shows_only_a_run_of_the_items_start_cell():
    other_cell = OTHER_CELLS[1]
    with pytest.raises(ValueError, match="the run shown for item .* is not a run of its start cell"):
        build_messages(TABLE, ITEM, other_cell)
    elsewhere = RunRecord("elsewhere", START, 0, "failed", 41.0, None, None, {})
    with pytest.raises(ValueError, match="is not a run of its start cell"):
        build_messages(TABLE, ITEM, elsewhere)


def test_an_item_whose_start_cell_has_a_successful_run_has_no_prompt():
    """Whichever repeat the seed draws: 2g/4 timed out once and succeeded once."""
    for start in (config("512m", "200"), config("2g", "4")):
        item = Item(SCENARIO.scenario_id, start, "2g")
        with pytest.raises(ValueError, match="starts from a configuration with a successful run"):
            start_runs(TABLE, item)
        with pytest.raises(ValueError, match="starts from a configuration with a successful run"):
            distinct_prompt_runs(TABLE, item)
        for seed in range(4):
            with pytest.raises(ValueError, match="starts from a configuration with a successful run"):
                shown_run(TABLE, item, seed)
        for run in TABLE.cell_runs(SCENARIO.scenario_id, start):
            with pytest.raises(ValueError, match="starts from a configuration with a successful run"):
                build_messages(TABLE, item, run)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
