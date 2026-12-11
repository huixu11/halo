"""Check that this machine runs real Spark as the replay table was recorded: Java and PySpark present, a SparkSession
starting, each job running to its reference result, and its metrics and releases read back. Prints one JSON report and
exits 1 when any check fails.

  python -m halo.environments.tasks.sparkpilot_service.spark_check [--jobs agg_skew,...] [--out report.json]
"""

import argparse
import importlib.metadata
import json
import os
import shutil
import statistics
import subprocess
import sys
from collections.abc import Callable, Iterable
from typing import Any

from .client import REPLAY_PATHS, ReplayTable


def reference_cell(table: ReplayTable, job: str) -> list[dict]:
    """The recorded runs of the job's fastest original-code cell whose every run gave the reference result: a cell
    real Spark should run to that result again."""
    reference = table.reference_checksum[job]
    cells = [
        recs
        for (cell_job, rewrite, _), recs in table.by_cell.items()
        if cell_job == job
        and rewrite == "none"
        and all(r["status"] == "success" and r["output_checksum"] == reference for r in recs)
    ]
    if not cells:
        raise ValueError(f"the replay table holds no cell of {job} whose every run gave its reference result")
    return min(cells, key=lambda recs: statistics.median(r["job_wall_s"] for r in recs))


def _major(version: str | None) -> str | None:
    return None if not version else version.split(".")[0]


def _check(name: str, ok: bool, detail: str, job: str | None = None) -> dict[str, Any]:
    return {"check": name, **({"job": job} if job else {}), "ok": ok, "detail": detail}


def check_installation() -> list[dict[str, Any]]:
    """Java on PATH and PySpark importable, with the releases found."""
    java = shutil.which("java")
    if java is None:
        java_check = _check("java", False, "no java on PATH: install Java 17 (openjdk-17-jre-headless)")
    else:
        shown = subprocess.run([java, "-version"], capture_output=True, text=True).stderr.strip().splitlines()
        java_check = _check("java", True, shown[0] if shown else java)
    try:
        pyspark = importlib.metadata.version("pyspark")
        pyspark_check = _check("pyspark", True, f"pyspark {pyspark}")
    except importlib.metadata.PackageNotFoundError:
        pyspark_check = _check("pyspark", False, "pyspark is not installed: pip install the release the table names")
    return [java_check, pyspark_check]


def check_run(record: dict[str, Any], recorded: dict[str, Any], reference_checksum: str) -> list[dict[str, Any]]:
    """The checks of one live run of a reference cell against that cell's recorded run."""
    job, env, metrics = record["job"], record.get("env") or {}, record.get("metrics") or {}
    started = record["status"] != "infra_error" and (env.get("executors_at_start") or 0) >= 1
    error = record.get("error_summary") or ""
    checks = [
        _check(
            "spark_session",
            started,
            f"started in {record.get('startup_s')}s with {env.get('executors_at_start')} executor(s)"
            if started
            else f"no SparkSession with an executor: {error}",
            job,
        ),
        _check(
            "job_run",
            record["status"] == "success",
            f"{record['status']} in {record.get('job_wall_s')}s" + (f": {error}" if error else ""),
            job,
        ),
        _check(
            "correct_result",
            record.get("output_checksum") == reference_checksum,
            f"checksum {record.get('output_checksum')}, reference {reference_checksum}",
            job,
        ),
        _check(
            "metrics",
            bool(metrics.get("event_log_found") and metrics.get("event_log_complete") and metrics.get("num_tasks")),
            f"event log found {metrics.get('event_log_found')}, complete {metrics.get('event_log_complete')}, "
            f"{metrics.get('num_tasks')} tasks",
            job,
        ),
    ]
    want = recorded.get("env") or {}
    same_spark = env.get("spark_version") == want.get("spark_version")
    same_java = _major(env.get("java_version")) == _major(want.get("java_version"))
    checks.append(
        _check(
            "releases",
            same_spark and same_java,
            f"Spark {env.get('spark_version')} on Java {env.get('java_version')}; the table was recorded on Spark "
            f"{want.get('spark_version')} on Java {want.get('java_version')}",
            job,
        )
    )
    return checks


def run_checks(
    table: ReplayTable, jobs: Iterable[str], run: Callable[..., dict[str, Any]], timeout_s: int
) -> dict[str, Any]:
    """The report: the installation checks and, when they pass, one live run of each job's reference cell."""
    checks = check_installation()
    runs = []
    if all(c["ok"] for c in checks):
        for job in jobs:
            recorded = reference_cell(table, job)
            seed, scale = table.data_params[job]
            record = run(job, recorded[0]["config"], seed=seed, scale=scale, timeout_s=timeout_s, host="check")
            checks += check_run(record, recorded[0], table.reference_checksum[job])
            runs.append({key: record.get(key) for key in ("record_id", "config", "status", "job_wall_s", "env")})
    return {"ok": all(c["ok"] for c in checks), "checks": checks, "runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", default=None, help="comma-separated jobs to run; default every job in the table")
    ap.add_argument("--timeout", type=int, default=300, help="seconds one run may take")
    ap.add_argument("--out", default=None, help="also write the report here")
    a = ap.parse_args()

    from . import runner

    table = ReplayTable.from_files(list(REPLAY_PATHS))
    jobs = a.jobs.split(",") if a.jobs else sorted(table.data_params)
    unknown = sorted(set(jobs) - set(table.data_params))
    if unknown:
        ap.error(f"--jobs {','.join(unknown)}: not in the replay table, which holds {sorted(table.data_params)}")
    report = run_checks(table, jobs, runner.run_one, a.timeout)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            f.write(text + "\n")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
