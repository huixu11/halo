"""Parse a Spark event log (plain JSON lines) into a flat metrics dict."""

import glob
import json
import os


def _pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def _strip_frames(s):
    """Drop Java stack frames ('at ...' lines), keep message / Caused by lines."""
    lines = [line.strip() for line in (s or "").splitlines()]
    return " | ".join(line for line in lines if line and not line.startswith(("at ", "...")))


def find_event_log(event_dir):
    """Return the event log file (single-file mode) or the newest events_* file (rolling mode)."""
    files = [
        f
        for f in glob.glob(os.path.join(event_dir, "**", "*"), recursive=True)
        if os.path.isfile(f) and not os.path.basename(f).startswith((".", "appstatus"))
    ]
    return max(files, key=os.path.getsize) if files else None


def parse_event_log(path, max_reason_chars=500):
    m = {
        "event_log_found": False,
        "event_log_complete": False,
        "num_jobs": 0,
        "num_failed_jobs": 0,
        "num_stages": 0,
        "num_failed_stages": 0,
        "failed_stage": None,  # first failed stage {stage_id, attempt, name, num_tasks, failure_reason}
        "num_tasks": 0,
        "num_failed_tasks": 0,
        "task_end_reasons": {},  # e.g. {"Success": 40, "ExecutorLostFailure": 4}
        "executors_added": 0,
        "executors_removed": 0,
        "executor_removed_reasons": [],
        "task_run_time_ms": {"sum": 0, "max": None, "p50": None, "p95": None},
        "gc_time_ms_sum": 0,
        "peak_execution_memory_max_bytes": 0,
        "executor_peak_jvm_heap_bytes": 0,
        "driver_peak_jvm_heap_bytes": 0,
        "memory_bytes_spilled": 0,
        "disk_bytes_spilled": 0,
        "shuffle_read_bytes": 0,
        "shuffle_read_records": 0,
        "shuffle_write_bytes": 0,
        "shuffle_write_records": 0,
        "result_size_bytes_sum": 0,
    }
    if not path or not os.path.exists(path):
        return m
    m["event_log_found"] = True
    m["event_log_complete"] = not path.endswith(".inprogress")
    run_times = []
    with open(path, errors="replace") as f:
        for line in f:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue  # truncated last line of an .inprogress log
            ev = e.get("Event")
            if ev == "SparkListenerJobEnd":
                m["num_jobs"] += 1
                if (e.get("Job Result") or {}).get("Result") != "JobSucceeded":
                    m["num_failed_jobs"] += 1
            elif ev == "SparkListenerStageCompleted":
                si = e.get("Stage Info", {})
                m["num_stages"] += 1
                if si.get("Failure Reason"):
                    m["num_failed_stages"] += 1
                    if m["failed_stage"] is None:
                        m["failed_stage"] = {
                            "stage_id": si.get("Stage ID"),
                            "attempt": si.get("Stage Attempt ID"),
                            "name": si.get("Stage Name"),
                            "num_tasks": si.get("Number of Tasks"),
                            "failure_reason": _strip_frames(si.get("Failure Reason"))[:max_reason_chars],
                        }
            elif ev == "SparkListenerTaskEnd":
                m["num_tasks"] += 1
                reason = (e.get("Task End Reason") or {}).get("Reason", "Unknown")
                m["task_end_reasons"][reason] = m["task_end_reasons"].get(reason, 0) + 1
                if reason != "Success":
                    m["num_failed_tasks"] += 1
                tm = e.get("Task Metrics") or {}
                if tm:
                    run_times.append(tm.get("Executor Run Time", 0))
                    m["gc_time_ms_sum"] += tm.get("JVM GC Time", 0)
                    m["peak_execution_memory_max_bytes"] = max(
                        m["peak_execution_memory_max_bytes"],
                        tm.get("Peak Execution Memory", 0),
                        tm.get("Peak On Heap Execution Memory", 0),
                    )
                    m["memory_bytes_spilled"] += tm.get("Memory Bytes Spilled", 0)
                    m["disk_bytes_spilled"] += tm.get("Disk Bytes Spilled", 0)
                    m["result_size_bytes_sum"] += tm.get("Result Size", 0)
                    sr = tm.get("Shuffle Read Metrics") or {}
                    m["shuffle_read_bytes"] += sr.get("Remote Bytes Read", 0) + sr.get("Local Bytes Read", 0)
                    m["shuffle_read_records"] += sr.get("Total Records Read", 0)
                    sw = tm.get("Shuffle Write Metrics") or {}
                    m["shuffle_write_bytes"] += sw.get("Shuffle Bytes Written", 0)
                    m["shuffle_write_records"] += sw.get("Shuffle Records Written", 0)
                tem = e.get("Task Executor Metrics") or {}
                m["executor_peak_jvm_heap_bytes"] = max(m["executor_peak_jvm_heap_bytes"], tem.get("JVMHeapMemory", 0))
            elif ev == "SparkListenerStageExecutorMetrics":
                peak = (e.get("Executor Metrics") or {}).get("JVMHeapMemory", 0)
                if e.get("Executor ID") == "driver":
                    m["driver_peak_jvm_heap_bytes"] = max(m["driver_peak_jvm_heap_bytes"], peak)
                else:
                    m["executor_peak_jvm_heap_bytes"] = max(m["executor_peak_jvm_heap_bytes"], peak)
            elif ev == "SparkListenerExecutorAdded":
                m["executors_added"] += 1
            elif ev == "SparkListenerExecutorRemoved":
                m["executors_removed"] += 1
                if len(m["executor_removed_reasons"]) < 5:
                    m["executor_removed_reasons"].append((e.get("Removed Reason") or "")[:200])
    if run_times:
        m["task_run_time_ms"] = {
            "sum": sum(run_times),
            "max": max(run_times),
            "p50": _pct(run_times, 0.5),
            "p95": _pct(run_times, 0.95),
        }
    return m
