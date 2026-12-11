#!/usr/bin/env python
"""The real-Spark environment check, with the run faked: each job runs its fastest always-correct recorded cell, and
a missing Java, a SparkSession that never started, a wrong result, an incomplete event log or other Spark or Java
releases than the table's fail the report."""

import json
import sys
from unittest import mock

import pytest

from halo.environments.tasks.sparkpilot_service import spark_check
from halo.environments.tasks.sparkpilot_service.client import REPLAY_PATHS, ReplayTable
from scripts.environments.sparkpilot.training_run import RUNS_MOUNT, build_spark_check_command

ENV = {"host": "modal", "spark_version": "4.1.4", "java_version": "17.0.21.1", "executors_at_start": 1}
METRICS = {"event_log_found": True, "event_log_complete": True, "num_tasks": 16}


def _record(cell, run_idx, wall, checksum="111", status="success"):
    config = {"spark.executor.memory": "1g", "spark.sql.shuffle.partitions": cell}
    return {
        "record_id": f"agg_skew|{cell}|r{run_idx}",
        "job": "agg_skew",
        "cell_id": cell,
        "run_idx": run_idx,
        "config": config,
        "status": status,
        "output_checksum": checksum if status == "success" else None,
        "job_wall_s": wall,
        "seed": 0,
        "job_params": {"scale": 1.0},
        "env": ENV,
    }


# "fast" is fastest but wrong once, "slow" is always correct, "mid" is the cell the check must run.
TABLE = ReplayTable(
    [
        _record("fast", 0, 1.0),
        _record("fast", 1, 1.0, checksum="999"),
        _record("fast", 2, 1.0),
        _record("mid", 0, 4.0),
        _record("mid", 1, 5.0),
        _record("slow", 0, 9.0),
        _record("slow", 1, 9.0),
        _record("broken", 0, 2.0, status="failure"),
        _record("broken", 1, 2.0, status="failure"),
    ]
)


def _live(**changes):
    """A run of ``mid`` that passes every check, with ``changes`` applied."""
    record = {
        **_record("mid", 0, 4.2),
        "startup_s": 3.0,
        "metrics": dict(METRICS),
        "env": {**ENV, "host": "check", "java_version": "17.0.13"},
    }
    for key, value in changes.items():
        if key in ("env", "metrics"):
            record[key] = {**record[key], **value}
        else:
            record[key] = value
    return record


@pytest.fixture
def installed(monkeypatch):
    monkeypatch.setattr(spark_check.shutil, "which", lambda name: "/usr/bin/java")
    monkeypatch.setattr(spark_check.subprocess, "run", lambda *a, **k: mock.Mock(stderr='openjdk version "17.0.13"\n'))
    monkeypatch.setattr(spark_check.importlib.metadata, "version", lambda name: "4.1.4")


def _report(record):
    run = mock.Mock(return_value=record)
    return spark_check.run_checks(TABLE, ["agg_skew"], run, timeout_s=60), run


def _failed(report):
    return sorted(c["check"] for c in report["checks"] if not c["ok"])


def test_each_job_runs_its_fastest_always_correct_cell(installed):
    report, run = _report(_live())
    assert report["ok"] and _failed(report) == []
    (call,) = run.call_args_list
    assert call.args == ("agg_skew", _record("mid", 0, 0)["config"])
    assert call.kwargs == {"seed": 0, "scale": 1.0, "timeout_s": 60, "host": "check"}
    assert [c["check"] for c in report["checks"]] == [
        "java",
        "pyspark",
        "spark_session",
        "job_run",
        "correct_result",
        "metrics",
        "releases",
    ]


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({"output_checksum": "999"}, ["correct_result"]),
        (
            {"status": "infra_error", "output_checksum": None, "env": {"executors_at_start": None}},
            ["correct_result", "job_run", "spark_session"],
        ),
        ({"status": "failure", "output_checksum": None, "error_summary": "OOM"}, ["correct_result", "job_run"]),
        ({"metrics": {"event_log_complete": False}}, ["metrics"]),
        ({"env": {"spark_version": "3.5.1"}}, ["releases"]),
        ({"env": {"java_version": "21.0.2"}}, ["releases"]),
    ],
)
def test_a_run_unlike_the_recorded_one_fails_its_check(installed, changes, failed):
    report, _ = _report(_live(**changes))
    assert not report["ok"] and _failed(report) == failed


def test_without_java_no_job_runs(installed, monkeypatch):
    monkeypatch.setattr(spark_check.shutil, "which", lambda name: None)
    report, run = _report(_live())
    assert _failed(report) == ["java"] and "openjdk-17" in report["checks"][0]["detail"]
    run.assert_not_called()


def test_without_pyspark_no_job_runs(installed, monkeypatch):
    def missing(name):
        raise spark_check.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(spark_check.importlib.metadata, "version", missing)
    report, run = _report(_live())
    assert _failed(report) == ["pyspark"]
    run.assert_not_called()


def test_a_job_with_no_always_correct_cell_is_refused():
    table = ReplayTable([_record("broken", 0, 2.0, status="failure"), _record("ok", 0, 1.0)])
    table.reference_checksum["agg_skew"] = "elsewhere"
    with pytest.raises(ValueError, match="no cell of agg_skew"):
        spark_check.reference_cell(table, "agg_skew")


def test_every_packaged_job_has_a_reference_cell_recorded_on_one_release():
    table = ReplayTable.from_files(list(REPLAY_PATHS))
    for job in table.data_params:
        recs = spark_check.reference_cell(table, job)
        assert all(r["status"] == "success" for r in recs)
        assert {(r["env"]["spark_version"], r["env"]["java_version"]) for r in recs} == {("4.1.4", "17.0.21.1")}


def test_the_stage_command_runs_the_check_and_writes_its_report(tmp_path, monkeypatch):
    command = build_spark_check_command(RUNS_MOUNT / "check", ["--jobs", "agg_skew"])
    assert command[:3] == ["python", "-m", "halo.environments.tasks.sparkpilot_service.spark_check"]
    assert command[command.index("--out") + 1] == "/runs/check/spark_check.json"
    out = tmp_path / "report.json"
    argv = [spark_check.__file__, "--jobs", "agg_skew", "--out", str(out)]
    report = {"ok": False, "checks": [], "runs": []}
    with (
        mock.patch.object(sys, "argv", argv),
        mock.patch.object(spark_check, "run_checks", return_value=report) as run_checks,
        pytest.raises(SystemExit) as exit_,
    ):
        spark_check.main()
    assert exit_.value.code == 1 and json.loads(out.read_text()) == report
    assert run_checks.call_args.args[1] == ["agg_skew"]


def test_an_unknown_job_is_refused_before_any_run(monkeypatch):
    with (
        mock.patch.object(sys, "argv", [spark_check.__file__, "--jobs", "no_such_job"]),
        mock.patch.object(spark_check, "run_checks") as run_checks,
        pytest.raises(SystemExit) as exit_,
    ):
        spark_check.main()
    assert exit_.value.code == 2
    run_checks.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
