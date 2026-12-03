"""Spark recovery prompts: the item's job, start configuration, budget and one drawn failed run of its start cell, the
grid's allowed values and the answer format, and nothing of the scenario's id, its parameters or another run."""

import pytest

from scripts.environments.spark_recovery.items import Item
from scripts.environments.spark_recovery.prompts import build_messages, shown_run
from scripts.environments.spark_recovery.replay_table import ReplayTable, RunRecord, Scenario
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


def test_the_prompt_holds_the_item_and_the_run_drawn_for_the_seed():
    shown_repeats = set()
    for seed in range(8):
        system, user = build_messages(TABLE, ITEM, seed)
        assert (system["role"], user["role"]) == ("system", "user")
        shown = shown_run(TABLE, ITEM, seed)
        shown_repeats.add(shown.repeat)
        text = user["content"]
        assert SCENARIO.description in text
        assert 'configuration:\n{"spark.executor.memory": "512m", "spark.sql.shuffle.partitions": "4"}' in text
        assert "Executor memory budget: 1g" in text
        assert f"Error class: {shown.error_class}\nError summary: {shown.error_summary}" in text
        assert "Runtime metrics:\n" + "\n".join(_metric_lines(shown)) in text, "in recorded order"
        text = system["content"]
        assert "spark.executor.memory: 512m, 1g, 2g\nspark.sql.shuffle.partitions: 4, 200" in text
        assert '{"spark.executor.memory": "...", "spark.sql.shuffle.partitions": "..."}' in text
        assert 'answer {"action": "escalate"} instead' in text
    assert shown_repeats == {0, 1}, "the seeds draw both repeats of the start cell"


def test_the_prompt_holds_nothing_of_the_scenario_id_its_parameters_or_another_run():
    for seed in range(8):
        text = "\n".join(message["content"] for message in build_messages(TABLE, ITEM, seed))
        (hidden,) = [run for run in REPEATS if run != shown_run(TABLE, ITEM, seed)]
        leaks = [SCENARIO.scenario_id, "scale-marker-5521", "0.918273", hidden.error_class, hidden.error_summary]
        leaks += [line for line in _metric_lines(hidden) if line not in _metric_lines(shown_run(TABLE, ITEM, seed))]
        leaks += ["31337", "OtherCellError", "other cell broke"]
        assert [leak for leak in leaks if leak in text] == []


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
    user = build_messages(table, Item("s", START, "512m"), seed=0)[1]["content"]
    assert f"What went wrong:\n{said}\n\nRuntime metrics:\nnone recorded" in user


def test_an_item_whose_start_cell_has_a_successful_run_has_no_prompt():
    """Whichever repeat the seed draws: 2g/4 timed out once and succeeded once."""
    for start in (config("512m", "200"), config("2g", "4")):
        for seed in range(4):
            with pytest.raises(ValueError, match="starts from a configuration with a successful run"):
                build_messages(TABLE, Item(SCENARIO.scenario_id, start, "2g"), seed)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
