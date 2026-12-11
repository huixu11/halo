"""Run ONE Spark job under ONE config in local-cluster mode and emit ONE JSON record.

Each run is a fresh child process (fresh driver JVM + executors), so a crashed/hung run
cannot poison the next one. The parent enforces a timeout and parses the event log.

CLI:
  python runner.py run --job agg_skew --config '{"spark.executor.memory":"512m"}' [--run-idx 0 --seed 0]
                       [--rewrite salt_keys] [--fault kill_executors]
  python runner.py local-grid --job agg_skew --limit 5 --out results/local.jsonl
  python runner.py specs --job shuffle_agg --reps 3   # one JSON line per run of every variant and cell
"""

import argparse
import contextlib
import datetime as dt
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if __package__:  # imported from Halo
    from .eventlog import find_event_log, parse_event_log
    from .faults import FaultInjector
    from .grid import FAULTS, FIXED_CONF, GRID, REWRITES, all_cells, cell_id, record_id, variants
else:  # run as a script
    sys.path.insert(0, HERE)
    from eventlog import find_event_log, parse_event_log
    from faults import FaultInjector
    from grid import FAULTS, FIXED_CONF, GRID, REWRITES, all_cells, cell_id, record_id, variants

SCHEMA_VERSION = "0.2"
MAX_ERR_CHARS = 1500

# Defaults for grid keys that a caller leaves out.
DEFAULT_CONFIG = {
    "spark.executor.memory": "1g",
    "spark.sql.shuffle.partitions": "200",
    "spark.sql.adaptive.enabled": "true",
    "spark.sql.autoBroadcastJoinThreshold": "10m",
    "spark.driver.maxResultSize": "1g",
    "spark.executor.cores": "4",
}


# ----------------------------------------------------------------------------- child side
def _child(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)
    res = {"phase": "starting"}

    def dump():
        with open(out_path, "w") as f:
            json.dump(res, f)

    t0 = time.perf_counter()
    try:
        from jobs import JOBS  # noqa: PLC0415 - imports pyspark, which Halo does not depend on
        from pyspark.sql import SparkSession  # noqa: PLC0415 - pyspark is optional

        b = SparkSession.builder.appName(f"rec-{spec['job']}")
        for k, v in {**spec["fixed_conf"], **spec["config"]}.items():
            b = b.config(k, v)
        b = b.config("spark.eventLog.dir", "file://" + spec["event_dir"])
        b = b.config("spark.local.dir", spec["local_dir"])
        spark = b.getOrCreate()
        sc = spark.sparkContext
        sc.setLogLevel("ERROR")
        res["app_id"] = sc.applicationId
        res["spark_home"] = os.environ.get("SPARK_HOME") or os.path.dirname(__import__("pyspark").__file__)
        res["spark_version"] = spark.version
        res["java_version"] = sc._jvm.System.getProperty("java.version")

        # wait until at least one executor registered, so job time excludes executor JVM startup
        deadline = time.time() + 90
        while sc._jsc.sc().getExecutorMemoryStatus().size() < 2 and time.time() < deadline:
            time.sleep(0.2)
        res["executors_at_start"] = sc._jsc.sc().getExecutorMemoryStatus().size() - 1
        res["startup_s"] = round(time.perf_counter() - t0, 3)
        res["phase"] = "running"
        dump()

        injector = None
        if spec["fault"] != "none":
            injector = FaultInjector(spec["fault"], res["app_id"], spec["local_dir"])
            injector.start()
        tj = time.perf_counter()
        try:
            out = JOBS[spec["job"]](spark, seed=spec["seed"], scale=spec["scale"], rewrite=spec["rewrite"])
            res["job_wall_s"] = round(time.perf_counter() - tj, 3)
            res.update(out)
            res["status"] = "success"
        except Exception as e:  # job failure = the thing we are recording
            res["job_wall_s"] = round(time.perf_counter() - tj, 3)
            res["status"] = "failure"
            res["error_raw"] = f"{type(e).__name__}: {e}"[:20000]
        if injector:
            injector.stop()
            res["fault_log"] = injector.log
        res["phase"] = "stopping"
        dump()
        with contextlib.suppress(Exception):
            spark.stop()  # flushes + finalizes the event log
        res["phase"] = "done"
    except Exception as e:  # infra failure (session could not start etc.)
        res["status"] = res.get("status") or "infra_error"
        res["error_raw"] = res.get("error_raw") or f"{type(e).__name__}: {e}"[:20000]
    dump()


# ----------------------------------------------------------------------------- parent side
_EXEC_SIGNAL = re.compile(
    r"(java\.lang\.OutOfMemoryError[^\n]*|GC overhead limit exceeded|"
    r"SparkOutOfMemoryError[^\n]*|Container killed[^\n]*)"
)


def scan_executor_logs(res, cleanup=True):
    """local-cluster writes executor stdout/stderr to $SPARK_HOME/work/<app-id>/<exec-id>/.
    The driver-side error often hides the real cause (e.g. 'RejectedExecutionException ... Shutting
    down' when the executor actually died of OOM), so grep the executor stderr for signals."""
    app_id, home = res.get("app_id"), res.get("spark_home")
    if not app_id or not home:
        return []
    d = os.path.join(home, "work", app_id)
    signals = []
    if os.path.isdir(d):
        for root, _, files in os.walk(d):
            if "stderr" in files:
                try:
                    with open(os.path.join(root, "stderr"), errors="replace") as f:
                        txt = f.read()
                except OSError:
                    continue
                for m in _EXEC_SIGNAL.findall(txt):
                    sig = m.strip()[:200]
                    if sig not in signals:
                        signals.append(sig)
        if cleanup:
            shutil.rmtree(d, ignore_errors=True)
    return signals[:5]


_KEY_LINE = re.compile(r"(Exception|Error|Caused by|Reason|maxResultSize|exited|Lost|killed)", re.I)


def summarize_error(raw, limit=MAX_ERR_CHARS):
    """Keep the first line + the informative lines of a (Java) stack trace, drop 'at ...' frames."""
    if not raw:
        return None
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    keep, seen = [], set()
    for i, line in enumerate(lines):
        if line.startswith(("at ", "...")):
            continue
        if (i == 0 or _KEY_LINE.search(line)) and line not in seen:
            keep.append(line)
            seen.add(line)
    return " | ".join(keep)[:limit]


def classify_failure(text, exec_signals=()):
    """Coarse failure label. Order matters: most specific first."""
    tl = (text or "").lower()
    if "maxresultsize" in tl:
        return "driver_max_result_size"
    if "not enough memory to build and broadcast" in tl:
        return "broadcast_oom_driver"
    if any("outofmemory" in s.lower() or "gc overhead" in s.lower() for s in exec_signals):
        return "executor_oom"
    if "executorlostfailure" in tl or "exited caused by one of the running tasks" in tl:
        return "executor_lost"  # died without an OOM in its log, e.g. killed (exit code 137)
    if "fetchfailed" in tl or "has failed the maximum allowable" in tl:
        return "fetch_failed"  # shuffle output missing
    if "outofmemory" in tl or "java heap space" in tl or "gc overhead" in tl:
        return "driver_oom"
    if "py4jnetworkerror" in tl or "connection refused" in tl or "answer from java side is empty" in tl:
        return "driver_crash"
    return "other"


def run_one(
    job,
    config,
    run_idx=0,
    seed=0,
    scale=1.0,
    timeout_s=300,
    keep_tmp=False,
    host="local",
    rewrite="none",
    fault="none",
):
    if rewrite != "none" and rewrite not in REWRITES[job]:
        raise ValueError(f"{job} has no rewrite {rewrite!r}; one of {sorted(REWRITES[job])}")
    if fault != "none" and fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}; one of {FAULTS}")
    config = {**DEFAULT_CONFIG, **{k: str(v) for k, v in config.items()}}
    cfg_grid = {k: config[k] for k in GRID}
    tmp = tempfile.mkdtemp(prefix="sparkrec-")
    event_dir = os.path.join(tmp, "events")
    os.makedirs(event_dir)
    local_dir = os.path.join(tmp, "local")
    os.makedirs(local_dir)
    spec = {
        "job": job,
        "config": config,
        "fixed_conf": FIXED_CONF,
        "seed": seed,
        "scale": scale,
        "rewrite": rewrite,
        "fault": fault,
        "event_dir": event_dir,
        "local_dir": local_dir,
    }
    spec_path, out_path = os.path.join(tmp, "spec.json"), os.path.join(tmp, "out.json")
    with open(spec_path, "w") as f:
        json.dump(spec, f)

    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + os.pathsep + env.get("PYTHONPATH", "")
    started_at = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "_child", spec_path, out_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
        text=True,
        errors="replace",
    )
    timed_out = False
    try:
        log, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        log, _ = proc.communicate()
    total_wall = round(time.perf_counter() - t0, 3)

    res = {}
    if os.path.exists(out_path):
        with open(out_path) as f, contextlib.suppress(json.JSONDecodeError):
            res = json.load(f)
    metrics = parse_event_log(find_event_log(event_dir))
    exec_signals = scan_executor_logs(res, cleanup=not keep_tmp)

    status = "timeout" if timed_out else res.get("status") or "infra_error"
    raw_err = res.get("error_raw")
    if status in ("infra_error",) and not raw_err:
        raw_err = f"child exited rc={proc.returncode}; log tail: {(log or '')[-3000:]}"
    if status == "timeout":
        raw_err = f"timeout after {timeout_s}s in phase={res.get('phase')}"

    fail_text = " ".join(
        filter(
            None,
            [
                raw_err,
                (metrics.get("failed_stage") or {}).get("failure_reason"),
                " ".join(metrics.get("executor_removed_reasons", [])),
            ],
        )
    )
    failure_type = None
    if status == "failure":
        failure_type = classify_failure(fail_text, exec_signals)
    elif status == "timeout":
        failure_type = "timeout"
    elif status == "infra_error":
        failure_type = "infra_error"

    rec = {
        "schema_version": SCHEMA_VERSION,
        "record_id": record_id(job, cell_id(cfg_grid), run_idx, rewrite, fault),
        "job": job,
        "rewrite": rewrite,  # code variant from grid.REWRITES, "none" = original
        "fault": fault,  # injected runtime fault from grid.FAULTS, "none" = none
        "fault_log": res.get("fault_log"),  # what the injector did, e.g. [{"t_s": 1.0, "killed_executors": 1}]
        "job_params": {"scale": scale},
        "cell_id": cell_id(cfg_grid),
        "config": cfg_grid,
        "fixed_conf": FIXED_CONF,
        "run_idx": run_idx,
        "seed": seed,
        "status": status,  # success | failure | timeout | infra_error
        "failure_type": failure_type,
        "error_summary": summarize_error(raw_err),
        "executor_log_signals": exec_signals,  # e.g. ["java.lang.OutOfMemoryError: Java heap space"]
        "job_wall_s": res.get("job_wall_s") if status in ("success", "failure") else None,
        "startup_s": res.get("startup_s"),
        "total_wall_s": total_wall,
        "output_rows": res.get("output_rows"),
        "output_checksum": res.get("output_checksum"),
        "metrics": metrics,
        "env": {
            "host": host,
            "spark_version": res.get("spark_version"),
            "java_version": res.get("java_version"),
            "python": platform.python_version(),
            "executors_at_start": res.get("executors_at_start"),
        },
        "started_at": started_at,
    }
    if keep_tmp:
        rec["tmp_dir"] = tmp
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    return rec


# ----------------------------------------------------------------------------- CLI
def _print_short(r):
    variant = "".join(f" {k}={r[k]}" for k in ("rewrite", "fault") if r[k] != "none")
    print(
        f"[{r['status']:<8}] {r['job']:<15}{variant} mem={r['config']['spark.executor.memory']:<5} "
        f"cores={r['config']['spark.executor.cores']} job={r['job_wall_s']}s total={r['total_wall_s']}s "
        f"type={r['failure_type']} checksum={r['output_checksum']}",
        file=sys.stderr,
    )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_child":
        _child(sys.argv[2], sys.argv[3])
        return
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one job+config, print one JSON line")
    r.add_argument("--job", required=True)
    r.add_argument("--config", default="{}", help="JSON dict of grid keys")
    r.add_argument("--run-idx", type=int, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--scale", type=float, default=1.0)
    r.add_argument("--timeout", type=int, default=300)
    r.add_argument("--keep-tmp", action="store_true")
    r.add_argument("--rewrite", default="none", help="a rewrite of the job from grid.REWRITES")
    r.add_argument("--fault", default="none", choices=("none", *FAULTS))
    r.add_argument("--host", default="local", help="where the run ran, recorded in env.host")
    sp = sub.add_parser("specs", help="print one JSON line per run of every variant and cell of the jobs")
    sp.add_argument("--job", required=True, nargs="+")
    sp.add_argument("--reps", type=int, default=3)
    g = sub.add_parser("local-grid", help="run part of the grid locally (sequential)")
    g.add_argument("--job", required=True)
    g.add_argument("--limit", type=int, default=5)
    g.add_argument("--reps", type=int, default=1)
    g.add_argument("--out", default="results/local.jsonl")
    g.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()

    if a.cmd == "run":
        rec = run_one(
            a.job,
            json.loads(a.config),
            a.run_idx,
            a.seed,
            a.scale,
            a.timeout,
            a.keep_tmp,
            host=a.host,
            rewrite=a.rewrite,
            fault=a.fault,
        )
        _print_short(rec)
        print(json.dumps(rec, ensure_ascii=False))
    elif a.cmd == "specs":
        for job in a.job:
            for rewrite in variants(job):
                for cell in all_cells():
                    for rep in range(a.reps):
                        rid = record_id(job, cell["cell_id"], rep, rewrite)
                        spec = {"job": job, "rewrite": rewrite, "run_idx": rep, "record_id": rid, **cell}
                        print(json.dumps(spec))
    elif a.cmd == "local-grid":
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "a") as f:
            for cell in all_cells()[: a.limit]:
                for rep in range(a.reps):
                    rec = run_one(a.job, cell["config"], run_idx=rep, seed=0, timeout_s=a.timeout)
                    rec["cell_index"] = cell["cell_index"]
                    _print_short(rec)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()


if __name__ == "__main__":
    main()
