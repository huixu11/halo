"""The Spark recovery recorder, with stand-in job processes in place of Spark: a plan's cells come repeat by repeat, a
recording resumes from its raw runs, a job past the time limit is a timeout, and assembly judges each success by the
digest most successes share, summarizes each failure, reads each event log and refuses an incomplete grid."""

import argparse
import gzip
import json
import re
import sys
import time
from dataclasses import asdict, replace

import pytest

from scripts.environments.spark_recovery import recorder
from scripts.environments.spark_recovery.action_space import MEMORY_PARAMETER, ActionSpace
from scripts.environments.spark_recovery.job_process import EVENT_LOG_DIR, RESULT_FILE, JobResult
from scripts.environments.spark_recovery.recorder import (
    EVENT_LOGS_DIR,
    RAW_RUNS_FILE,
    TABLE_DIR,
    Cell,
    Plan,
    RawRun,
    add_plan_arguments,
    assemble_table,
    execute_cell,
    parse_plan,
    pending_cells,
    read_raw_runs,
    record_outcomes,
    record_raw_run,
    save_assembled_table,
)
from scripts.environments.spark_recovery.replay_table import Scenario, load_replay_table
from scripts.environments.spark_recovery.run_environment import FIXED_ENVIRONMENT
from scripts.environments.spark_recovery.scenarios import build_scenarios
from tests.cpu.environments.spark_recovery_recordings import BROADCAST_FAILURE_EVENTS, BROADCAST_RESULT_SIZE_TEXT
from tests.cpu.environments.spark_recovery_tables import SMALL_SPACE, config, scenario

# The host the small replay table was recorded on.
HOST = {
    "python": "3.12.16",
    "pyspark": "4.3.0",
    "java": 'openjdk version "17.0.21.1" 2026-11-17',
    "machine": {"platform": "Linux-4.19.0-gvisor-x86_64-with-glibc2.36", "cpus": 4, "memory_mib": 8192},
}
SPACE = ActionSpace({MEMORY_PARAMETER: ("512m", "2g")})
JOIN = Scenario("join-wide", "join", "Joins the sales table to the products table.", {"rows": 10})
SPARK_EXCEPTION = "org.apache.spark.SparkException"
EVENTS = "".join(line + "\n" for line in BROADCAST_FAILURE_EVENTS)
# A killed run's event log, cut inside its third line.
CUT_EVENTS = "".join(line + "\n" for line in BROADCAST_FAILURE_EVENTS[:2]) + BROADCAST_FAILURE_EVENTS[2][:90]


def _raw(cell: Cell, status: str, elapsed_s: float, digest: str | None = None, of: Scenario = JOIN) -> RawRun:
    """A raw run of ``cell`` of scenario ``of`` on HOST; a failure carries the broadcast failure's exception."""
    failed = status == "failed"
    return RawRun(
        scenario_id=cell.scenario_id,
        configuration=dict(cell.configuration),
        repeat=cell.repeat,
        job=of.job,
        parameters=dict(of.parameters),
        status=status,
        elapsed_s=elapsed_s,
        digest=digest,
        exception_class=SPARK_EXCEPTION if failed else None,
        exception_text=BROADCAST_RESULT_SIZE_TEXT if failed else None,
        event_log=None,
        host=HOST,
        environment=FIXED_ENVIRONMENT,
    )


def test_a_plan_runs_every_scenario_and_configuration_once_per_repeat_whole_repeats_first():
    cells = Plan(SMALL_SPACE, (scenario("a"), scenario("b")), repeats=2).cells()
    assert len(cells) == 2 * 2 * 6
    assert [(cell.scenario_id, cell.repeat) for cell in cells[::6]] == [("a", 0), ("b", 0), ("a", 1), ("b", 1)]
    assert [cell.configuration for cell in cells[:6]] == SMALL_SPACE.configurations()
    assert len({cell.stem for cell in cells}) == len(cells)
    reordered = Cell("a", {"spark.sql.shuffle.partitions": "4", MEMORY_PARAMETER: "1g"}, 1)
    in_order = Cell("a", config("1g", "4"), 1)
    assert (reordered.key, reordered.stem) == (in_order.key, in_order.stem)
    with pytest.raises(ValueError, match="at least one scenario once"):
        Plan(SMALL_SPACE, (scenario("a"),), repeats=0)


def _parse_plan(argv: list[str]) -> tuple[argparse.Namespace, Plan]:
    parser = argparse.ArgumentParser()
    add_plan_arguments(parser)
    return parse_plan(parser, argv)


def test_the_command_line_plans_the_scenarios_and_the_action_space_it_names(tmp_path):
    space = tmp_path / "space.json"
    parameters = {MEMORY_PARAMETER: ["512m", "2g"], "spark.driver.maxResultSize": ["64m", "1g"]}
    space.write_text(json.dumps(parameters), encoding="utf-8")
    ids = [scenario.scenario_id for scenario in build_scenarios()]
    options, plan = _parse_plan(
        ["--output-dir", str(tmp_path), "--action-space", str(space), "--scenarios", f"{ids[2]},{ids[0]}"]
    )
    assert options.output_dir == tmp_path
    assert [scenario.scenario_id for scenario in plan.scenarios] == [ids[2], ids[0]]
    assert dict(plan.space.parameters) == {
        MEMORY_PARAMETER: ("512m", "2g"),
        "spark.driver.maxResultSize": ("64m", "1g"),
    }
    assert (plan.repeats, len(plan.cells())) == (2, 2 * 2 * 4)
    _, full = _parse_plan(["--output-dir", "out", "--repeats", "3"])
    _, candidates = _parse_plan(["--output-dir", "out", "--with-candidates"])
    assert (full.scenarios, full.repeats) == (tuple(build_scenarios()), 3)
    assert (len(full.space.configurations()), len(candidates.space.configurations())) == (108, 324)


@pytest.mark.parametrize(
    ("argv", "problem"),
    [
        (["--scenarios", "word_count-small"], "no scenario ['word_count-small']"),
        (["--with-candidates", "--action-space", "space.json"], "--with-candidates extends the full grid"),
    ],
    ids=["unknown-scenario", "candidates-beside-an-action-space"],
)
def test_a_plan_off_the_scenarios_or_mixing_grids_exits_naming_the_problem(capsys, argv, problem):
    with pytest.raises(SystemExit):
        _parse_plan(["--output-dir", "out", *argv])
    assert problem in capsys.readouterr().err


def _job_script(event_log: str, events: str, then: str) -> str:
    """A stand-in job process: writes ``events`` as its event log ``event_log``, then runs ``then``."""
    return "\n".join(
        [
            "import pathlib, sys, time",
            f"events = pathlib.Path(sys.argv[1], {EVENT_LOG_DIR!r})",
            "events.mkdir()",
            f"(events / {event_log!r}).write_bytes({events.encode()!r})",
            then,
        ]
    )


def _execute_stand_in(monkeypatch, script: str, cell: Cell, time_limit_s: float = recorder.TIME_LIMIT_S):
    """:func:`execute_cell` of ``cell`` with ``script`` as its job process, on HOST."""
    monkeypatch.setattr(
        recorder,
        "build_job_command",
        lambda scenario, configuration, output_dir: [sys.executable, "-c", script, str(output_dir)],
    )
    monkeypatch.setattr(recorder, "describe_host", lambda: HOST)
    return execute_cell(cell, JOIN, time_limit_s)


def test_a_job_that_saves_its_result_is_recorded_with_its_event_log(monkeypatch):
    result = JobResult("failed", 7.065, None, SPARK_EXCEPTION, BROADCAST_RESULT_SIZE_TEXT, f"{EVENT_LOG_DIR}/app-1")
    save_result = f"pathlib.Path(sys.argv[1], {RESULT_FILE!r}).write_text({json.dumps(asdict(result))!r})"
    cell = Cell(JOIN.scenario_id, {MEMORY_PARAMETER: "512m"}, 1)
    run, event_log = _execute_stand_in(monkeypatch, _job_script("app-1", EVENTS, save_result), cell)
    assert run == _raw(cell, "failed", 7.065)
    assert gzip.decompress(event_log).decode() == EVENTS


def test_a_job_past_the_time_limit_is_killed_and_recorded_as_a_timeout_with_its_partial_log(monkeypatch):
    cell = Cell(JOIN.scenario_id, {MEMORY_PARAMETER: "512m"}, 0)
    start = time.monotonic()
    run, event_log = _execute_stand_in(
        monkeypatch, _job_script("app-1.inprogress", CUT_EVENTS, "time.sleep(60)"), cell, 2
    )
    assert time.monotonic() - start < 30, "the job process was killed, not waited for"
    assert run == _raw(cell, "timeout", 2)
    assert gzip.decompress(event_log).decode() == CUT_EVENTS


def test_a_job_that_exits_without_a_result_raises_with_the_end_of_its_log(monkeypatch):
    crash = "print('Error: the executor JVM did not start', flush=True); sys.exit(3)"
    cell = Cell(JOIN.scenario_id, {MEMORY_PARAMETER: "512m"}, 0)
    with pytest.raises(RuntimeError, match="exited with code 3 and saved no result; the end of its log:\nError: the"):
        _execute_stand_in(monkeypatch, _job_script("app-1", "", crash), cell)


def test_raw_runs_read_back_as_recorded_and_leave_the_rest_of_the_plan_pending(tmp_path):
    plan = Plan(SPACE, (JOIN,), repeats=2)
    first, second, *rest = plan.cells()
    log = gzip.compress(EVENTS.encode())
    recorded = [
        record_raw_run(tmp_path, _raw(first, "failed", 7.7), log),
        record_raw_run(tmp_path, _raw(second, "success", 31.1, "10:aa"), None),
    ]
    assert recorded[0].event_log == f"{EVENT_LOGS_DIR}/{first.stem}.jsonl.gz"
    assert (tmp_path / recorded[0].event_log).read_bytes() == log
    assert recorded[1].event_log is None
    assert read_raw_runs(tmp_path) == recorded
    assert pending_cells(plan, read_raw_runs(tmp_path)) == rest
    assert read_raw_runs(tmp_path / "unrecorded") == []


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        (lambda run: json.dumps(asdict(run)), r":2: a second run of cell join-wide-\w+-r0, first run at line 1"),
        (lambda run: json.dumps(asdict(run))[:40], r":2: Unterminated string"),
        (lambda run: json.dumps({**asdict(run), "attempt": 1}), r":2: a raw run is a JSON object holding exactly"),
        (lambda run: json.dumps({**asdict(run), "status": "crashed"}), r":2: status 'crashed' is not one of"),
    ],
    ids=["repeated-cell", "cut-line", "off-shape", "unknown-status"],
)
def test_a_raw_run_that_does_not_decode_or_repeats_a_cell_fails_naming_its_line(tmp_path, line, problem):
    run = record_raw_run(
        tmp_path, _raw(Cell(JOIN.scenario_id, {MEMORY_PARAMETER: "2g"}, 0), "success", 31.1, "10:aa"), None
    )
    with (tmp_path / RAW_RUNS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(line(run) + "\n")
    with pytest.raises(ValueError, match=re.escape(str(tmp_path / RAW_RUNS_FILE)) + problem):
        read_raw_runs(tmp_path)


def test_a_cell_that_raised_stays_pending_while_the_others_are_recorded(tmp_path, capsys):
    plan = Plan(SPACE, (JOIN,), repeats=1)
    first, second = plan.cells()
    outcomes = [RuntimeError("the job process exited with code 3"), (_raw(second, "success", 31.1, "10:aa"), None)]
    with pytest.raises(
        RuntimeError, match="1 of 2 cells raised and stay pending .* the first: the job process exited"
    ):
        record_outcomes(tmp_path, outcomes, total=2)
    assert pending_cells(plan, read_raw_runs(tmp_path)) == [first]
    assert capsys.readouterr().out.splitlines() == [
        "1/2 raised: the job process exited with code 3",
        f"2/2 {second.stem}: success after 31.1 s",
    ]


def test_the_recorder_resumes_an_interrupted_recording_and_saves_the_table_once_complete(tmp_path, monkeypatch):
    space = tmp_path / "space.json"
    space.write_text(json.dumps({MEMORY_PARAMETER: ["512m", "2g"]}), encoding="utf-8")
    driver_result = build_scenarios()[1]
    argv = [
        "--output-dir",
        str(tmp_path / "out"),
        "--action-space",
        str(space),
        "--scenarios",
        driver_result.scenario_id,
    ]
    argv += ["--repeats", "1"]
    executed, failing = [], {"512m"}

    def execute(cell, scenario):
        executed.append(cell.configuration[MEMORY_PARAMETER])
        if cell.configuration[MEMORY_PARAMETER] in failing:
            raise RuntimeError("the job process exited with code 137")
        return _raw(cell, "success", 24.8, "2000000:228d1bd1ea619994618ff0c679cf3f39", of=scenario), None

    monkeypatch.setattr(recorder, "execute_cell", execute)
    with pytest.raises(RuntimeError, match="1 of 2 cells raised"):
        recorder.main(argv)
    assert not (tmp_path / "out" / TABLE_DIR).exists()
    failing.clear()
    recorder.main(argv)
    assert executed == ["512m", "2g", "512m"], "the rerun runs only the cell that raised"
    table = load_replay_table(tmp_path / "out" / TABLE_DIR)
    assert [(run.configuration[MEMORY_PARAMETER], run.status) for run in table.runs] == [
        ("512m", "success"),
        ("2g", "success"),
    ]


def test_assembly_judges_successes_by_the_reference_digest_and_reads_each_runs_error_and_log(tmp_path):
    plan = Plan(SPACE, (JOIN,), repeats=3)
    small_0, large_0, small_1, large_1, small_2, large_2 = plan.cells()
    record_raw_run(tmp_path, _raw(small_0, "failed", 7.7), gzip.compress(EVENTS.encode()))
    record_raw_run(tmp_path, _raw(small_1, "timeout", 300), gzip.compress(CUT_EVENTS.encode()))
    record_raw_run(tmp_path, _raw(small_2, "success", 29.0, "10:bb"), None)
    for cell, elapsed_s in ((large_0, 31.1), (large_1, 33.0), (large_2, 32.6)):
        record_raw_run(tmp_path, _raw(cell, "success", elapsed_s, "10:aa"), None)
    record_raw_run(tmp_path, _raw(Cell(JOIN.scenario_id, {MEMORY_PARAMETER: "2g"}, 3), "success", 9.0, "10:bb"), None)
    table = save_assembled_table(plan, tmp_path)
    assert [(run.status, run.elapsed_s) for run in table.runs] == [
        ("failed", 7.7),
        ("success", 31.1),
        ("timeout", 300),
        ("success", 33.0),
        ("wrong_output", 29.0),
        ("success", 32.6),
    ], "a success off the digest most successes share is a wrong output; a run off the plan stays out"
    failed, timeout = table.runs[0], table.runs[2]
    assert (failed.error_class, failed.error_summary) == (
        SPARK_EXCEPTION,
        "Job aborted due to stage failure: Total size of serialized results of 28 tasks (1027.5 MiB) is bigger than "
        "spark.driver.maxResultSize (1024.0 MiB)",
    )
    assert (failed.metrics["join_strategy"], failed.metrics["tasks_succeeded"]) == ("BroadcastHashJoin", 3)
    assert (timeout.error_class, timeout.error_summary, timeout.metrics["tasks_succeeded"]) == (None, None, 1)
    assert table.runs[1].metrics == {}
    assert table.recorder == {**HOST, "fixed_environment": FIXED_ENVIRONMENT, "repeats": 3}
    loaded = load_replay_table(tmp_path / TABLE_DIR)
    assert (loaded.runs, loaded.recorder) == (table.runs, table.recorder)


def test_two_digests_tied_for_the_reference_refuse_to_assemble(tmp_path):
    small_0, large_0, small_1, large_1 = Plan(SPACE, (JOIN,), repeats=2).cells()
    runs = [_raw(small_0, "failed", 7.7), _raw(small_1, "failed", 7.9)]
    runs += [_raw(large_0, "success", 31.1, "10:aa"), _raw(large_1, "success", 33.0, "10:bb")]
    with pytest.raises(ValueError, match="digests 10:aa and 10:bb tie with 1 successful runs each"):
        assemble_table(Plan(SPACE, (JOIN,), repeats=2), runs, tmp_path)


def test_an_incomplete_grid_refuses_to_assemble_naming_the_first_missing_cell(tmp_path):
    plan = Plan(SPACE, (JOIN,), repeats=2)
    cells = plan.cells()
    runs = [_raw(cell, "failed", 7.7) for cell in cells if cell != cells[2]]
    with pytest.raises(
        ValueError, match=f"1 of the plan's 4 cells have no run yet, the first {cells[2].stem}: run the"
    ):
        assemble_table(plan, runs, tmp_path)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"host": {**HOST, "pyspark": "4.2.0"}}, "the runs ran on 2 different hosts"),
        (
            {"environment": {**FIXED_ENVIRONMENT, "time_limit_s": 600}},
            "the runs ran on 2 different fixed environments",
        ),
        (
            {"parameters": {"rows": 20}},
            "ran join with {'rows': 20}, not scenario 'join-wide''s join with {'rows': 10}: record a changed scenario",
        ),
    ],
    ids=["another-host", "another-environment", "changed-scenario"],
)
def test_runs_of_another_host_environment_or_scenario_refuse_to_assemble(tmp_path, change, problem):
    plan = Plan(SPACE, (JOIN,), repeats=1)
    first, second = plan.cells()
    runs = [_raw(first, "failed", 7.7), replace(_raw(second, "success", 31.1, "10:aa"), **change)]
    with pytest.raises(ValueError, match=re.escape(problem)):
        assemble_table(plan, runs, tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
