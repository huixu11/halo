"""The Spark recovery replay table: a saved table loads back whole, a bad one fails naming the file and line or the
scenario, and the queries draw a repeat by sha256 and find the fastest success within a budget."""

import hashlib
import json
import re

import pytest

from scripts.environments.spark_recovery.action_space import MEMORY_PARAMETER
from scripts.environments.spark_recovery.replay_table import (
    RUNS_FILE,
    TABLE_FILE,
    ReplayTable,
    RunRecord,
    load_replay_table,
    save_replay_table,
)
from tests.cpu.environments.spark_recovery_tables import SMALL_SPACE, build_runs, config, scenario

ALL_FAIL = {(memory, partitions): [("failed", 30.0)] for memory in ("512m", "1g", "2g") for partitions in ("4", "200")}


def _recorded_table() -> ReplayTable:
    """Scenario a with errors and ordered metrics on its runs, scenario b failing everywhere."""
    runs = [
        RunRecord(
            "a",
            configuration,
            repeat,
            "success" if configuration["spark.sql.shuffle.partitions"] == "200" else "failed",
            12.5 + repeat,
            None if configuration["spark.sql.shuffle.partitions"] == "200" else "SparkOutOfMemoryError",
            None if configuration["spark.sql.shuffle.partitions"] == "200" else f"Unable to acquire memory ({repeat})",
            {"shuffle_spill_bytes": 4096 * repeat, "peak_memory": "380m", "failed_tasks": repeat},
        )
        for configuration in SMALL_SPACE.configurations()
        for repeat in (1, 0)
    ]
    return ReplayTable(
        SMALL_SPACE,
        [scenario("a"), scenario("b", job="scan")],
        runs + build_runs("b", ALL_FAIL),
        recorder={"spark": "3.5.1", "repeats": 2},
    )


def test_a_saved_table_loads_back_whole(tmp_path):
    table = _recorded_table()
    save_replay_table(table, tmp_path / "table")
    loaded = load_replay_table(tmp_path / "table")
    assert list(loaded.space.parameters.items()) == list(SMALL_SPACE.parameters.items())
    assert list(loaded.scenarios.values()) == list(table.scenarios.values())
    assert loaded.runs == table.runs
    recorded_order = ["shuffle_spill_bytes", "peak_memory", "failed_tasks"]
    assert [list(run.metrics) for run in loaded.runs[:12]] == [recorded_order] * 12
    assert loaded.recorder == {"spark": "3.5.1", "repeats": 2}
    with pytest.raises(FileExistsError, match="table.json exists"):
        save_replay_table(table, tmp_path / "table")


def _saved_with(tmp_path, change) -> str:
    """Save :func:`_recorded_table`, apply ``change`` to its runs as JSON objects and write them back; returns the
    runs file's path as a regex."""
    directory = tmp_path / "table"
    save_replay_table(_recorded_table(), directory)
    runs = [json.loads(line) for line in (directory / RUNS_FILE).read_text(encoding="utf-8").splitlines()]
    change(runs)
    (directory / RUNS_FILE).write_text("".join(json.dumps(run) + "\n" for run in runs), encoding="utf-8")
    return re.escape(str(directory / RUNS_FILE))


def _set(index: int, field: str, value):
    return lambda runs: runs[index].__setitem__(field, value)


def _off_grid(runs):
    runs[1]["configuration"][MEMORY_PARAMETER] = "4g"


def _unknown_parameter(runs):
    runs[1]["configuration"]["spark.executor.cores"] = "2"


def _duplicate(runs):
    runs.append(dict(runs[0]))


def _incomplete(runs):
    runs[:] = [run for run in runs if not (run["scenario_id"] == "b" and run["configuration"] == config("2g", "4"))]


def _missing_field(runs):
    del runs[4]["metrics"]


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (_set(2, "scenario_id", "ghost"), r":3: unknown scenario 'ghost'"),
        (_off_grid, r":2: configuration off the action space: spark.executor.memory = '4g' is not one of"),
        (_unknown_parameter, r":2: configuration off the action space: .*\['spark.executor.cores'\]"),
        (_duplicate, r":19: duplicate of {runs}:1, repeat 1 of scenario 'a'"),
        (_set(3, "status", "crashed"), r":4: status 'crashed' is not one of"),
        (_set(0, "elapsed_s", -1.0), r":1: elapsed_s -1.0 is not a finite, non-negative number"),
        (_set(0, "elapsed_s", float("inf")), r":1: elapsed_s inf is not a finite, non-negative number"),
        (_set(0, "elapsed_s", float("nan")), r":1: elapsed_s nan is not a finite, non-negative number"),
        (_set(2, "elapsed_s", 0.0), r":3: a successful run took 0 s"),
        (_set(5, "repeat", "1"), r":6: repeat '1' is not a non-negative integer"),
        (_missing_field, r":5: a RunRecord is a JSON object holding exactly \['scenario_id', "),
        (_incomplete, r": scenario 'b' has no run of 1 of the action space's configurations, the first"),
    ],
    ids=[
        "unknown-scenario",
        "configuration-off-grid",
        "configuration-with-an-unknown-parameter",
        "duplicate",
        "unknown-status",
        "negative-elapsed",
        "infinite-elapsed",
        "nan-elapsed",
        "instant-success",
        "repeat-not-an-integer",
        "missing-field",
        "incomplete-grid",
    ],
)
def test_loading_fails_on_a_bad_run_naming_the_file_and_line_or_the_scenario(tmp_path, change, problem):
    runs = _saved_with(tmp_path, change)
    with pytest.raises(ValueError, match=f"^{runs}" + problem.replace("{runs}", runs)):
        load_replay_table(tmp_path / "table")


def test_loading_fails_on_a_line_that_is_no_json_object(tmp_path):
    directory = tmp_path / "table"
    save_replay_table(_recorded_table(), directory)
    with (directory / RUNS_FILE).open("a", encoding="utf-8") as handle:
        handle.write('{"scenario_id": "a", "configur\n')
    with pytest.raises(ValueError, match=re.escape(str(directory / RUNS_FILE)) + ":19: Unterminated string"):
        load_replay_table(directory)


def test_loading_fails_on_a_scenario_listed_twice_naming_it(tmp_path):
    directory = tmp_path / "table"
    save_replay_table(_recorded_table(), directory)
    document = json.loads((directory / TABLE_FILE).read_text(encoding="utf-8"))
    document["scenarios"].append(document["scenarios"][0])
    (directory / TABLE_FILE).write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="scenario 'a' appears twice"):
        load_replay_table(directory)


def test_loading_fails_on_a_table_file_off_its_shape_naming_it(tmp_path):
    directory = tmp_path / "table"
    save_replay_table(_recorded_table(), directory)
    document = json.loads((directory / TABLE_FILE).read_text(encoding="utf-8"))
    del document["recorder"]
    (directory / TABLE_FILE).write_text(json.dumps(document), encoding="utf-8")
    table_file = re.escape(str(directory / TABLE_FILE))
    with pytest.raises(ValueError, match=f"^{table_file}: it holds exactly an action_space object"):
        load_replay_table(directory)


def test_a_cells_runs_come_in_repeat_order_and_sample_run_draws_one_by_sha256():
    shuffled = [build_runs("a", {("512m", "4"): [("failed", 30.0)] * 3})[repeat] for repeat in (2, 0, 1)]
    others = build_runs("a", {key: outcomes for key, outcomes in ALL_FAIL.items() if key != ("512m", "4")})
    table = ReplayTable(SMALL_SPACE, [scenario("a")], shuffled + others)
    cell = config("512m", "4")
    assert [run.repeat for run in table.cell_runs("a", cell)] == [0, 1, 2]
    keys = [f"7|item-{index}" for index in range(30)]
    drawn = [table.sample_run("a", cell, key).repeat for key in keys]
    assert set(drawn) == {0, 1, 2}, "different draw keys reach every repeat"
    assert drawn == [table.sample_run("a", cell, key).repeat for key in keys], "one key draws one repeat"
    assert drawn == [int.from_bytes(hashlib.sha256(key.encode()).digest(), "big") % 3 for key in keys]


def test_best_time_is_the_fastest_success_within_the_budget():
    runs = build_runs(
        "a",
        {
            ("512m", "4"): [("failed", 1.0)],
            ("512m", "200"): [("success", 11.0)],
            ("1g", "4"): [("failed", 2.0)],
            ("1g", "200"): [("success", 10.0), ("success", 9.0)],
            ("2g", "4"): [("timeout", 600.0)],
            ("2g", "200"): [("success", 5.0)],
        },
    )
    only_at_2g = {**ALL_FAIL, ("2g", "4"): [("success", 40.0)]}
    table = ReplayTable(SMALL_SPACE, [scenario("a"), scenario("b")], runs + build_runs("b", only_at_2g))
    assert [table.best_time("a", budget) for budget in ("512m", "1g", "2g")] == [11.0, 9.0, 5.0]
    assert [table.best_time("b", budget) for budget in ("512m", "1g", "2g")] == [None, None, 40.0]
    with pytest.raises(KeyError, match="no scenario 'ghost'"):
        table.best_time("ghost", "1g")
    with pytest.raises(ValueError, match="budget '4g' is not one of"):
        table.best_time("a", "4g")


def test_a_table_in_memory_names_a_bad_run_by_its_position():
    runs = build_runs("a", ALL_FAIL)
    with pytest.raises(ValueError, match=r"^runs:7: unknown scenario 'b'"):
        ReplayTable(SMALL_SPACE, [scenario("a")], runs + build_runs("b", {("1g", "4"): [("failed", 3.0)]}))
    with pytest.raises(ValueError, match=r"^runs: scenario 'a' has no run of 1 of the action space's"):
        ReplayTable(SMALL_SPACE, [scenario("a")], runs[:-1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
