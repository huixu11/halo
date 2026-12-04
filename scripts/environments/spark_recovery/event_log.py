"""The runtime metrics of one Spark run, read from its event log: how its stages and tasks ended, task run and garbage
collection times, memory, spill, shuffle and result volumes, lost executors and the joins its query planned. They
come in a fixed order with units in their names, and none names an application, a host, a time of day or a path."""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping

from scripts.environments.spark_recovery.error_text import scrub_error_text

FAILURE_LABEL_MAX_CHARS = 100
_TASK_KINDS = {"ResultTask": "result", "ShuffleMapTask": "shuffle map"}
# Task ends that ran their task to the end, successfully or not: a killed or lost task stopped part-way.
_RAN_TO_AN_END = {"Success", "ExceptionFailure"}
_NOT_FAILED = {"Success", "TaskKilled", "Resubmitted"}
_JOIN_OPERATOR = re.compile(
    r"\b(?:BroadcastHashJoin|BroadcastNestedLoopJoin|CartesianProduct|ShuffledHashJoin|SortMergeJoin)\b"
)
# An adaptive plan's description shows the plan it runs above the plan it started from.
_INITIAL_PLAN = "== Initial Plan =="

Metrics = dict[str, int | float | str]


def _decode_events(lines: Iterable[str], may_be_truncated: bool) -> list[dict]:
    """The events of an event log's lines; a last line cut mid-event is dropped when ``may_be_truncated``, and any
    other line that is no JSON raises naming it."""
    texts = list(lines)
    events = []
    for number, text in enumerate(texts, start=1):
        if not text.strip():
            continue
        try:
            events.append(json.loads(text))
        except json.JSONDecodeError as error:
            if may_be_truncated and number == len(texts):
                break
            raise ValueError(f"event log line {number} is no JSON event: {error}") from error
    return events


def _failure_label(reason: Mapping[str, object]) -> str:
    """How a failed task ended, without the ids, hosts or paths its end reason carries."""
    match reason["Reason"]:
        case "ExceptionFailure":
            label = (
                f"{reason['Class Name']}: {reason['Description']}" if reason["Description"] else reason["Class Name"]
            )
        case "ExecutorLostFailure":
            label = f"executor lost: {reason['Loss Reason']}"
        case "FetchFailed":
            label = "shuffle fetch failed"
        case other:
            label = other
    return scrub_error_text(str(label), FAILURE_LABEL_MAX_CHARS)


def _describe_stage(stage: Mapping[str, object], task_ends: list[dict]) -> str:
    """A stage attempt as its kind, read off the type of its stage's tasks, and its task count."""
    kinds = {_TASK_KINDS[event["Task Type"]] for event in task_ends if event["Stage ID"] == stage["Stage ID"]}
    kind = f"{kinds.pop()} stage" if len(kinds) == 1 else "stage"
    return f"{kind}, {stage['Number of Tasks']} tasks"


def _join_strategy(events: list[dict]) -> str | None:
    """The join operators of the last query plan the log describes, the plan it ran rather than the one it started
    from; None when it planned no join."""
    plans = [event["physicalPlanDescription"] for event in events if "physicalPlanDescription" in event]
    if not plans:
        return None
    joins = sorted(set(_JOIN_OPERATOR.findall(plans[-1].split(_INITIAL_PLAN, 1)[0])))
    return ", ".join(joins) or None


def parse_event_log(lines: Iterable[str], may_be_truncated: bool = False) -> Metrics:
    """The metrics of the run whose event log has ``lines``: ``failed_stage`` is the last stage attempt to fail, and
    a median is the lower middle value, one some task measured. A killed run's log ``may_be_truncated`` mid-event; a
    metric nothing in the log measured is left out."""
    events = _decode_events(lines, may_be_truncated)
    failed_stages = [
        event["Stage Info"]
        for event in events
        if event["Event"] == "SparkListenerStageCompleted" and "Failure Reason" in event["Stage Info"]
    ]
    task_ends = [event for event in events if event["Event"] == "SparkListenerTaskEnd"]
    reasons = [event["Task End Reason"] for event in task_ends]
    measured = [event["Task Metrics"] for event in task_ends if event.get("Task Metrics")]
    successes = [event for event in task_ends if event["Task End Reason"]["Reason"] == "Success"]
    succeeded = [event["Task Metrics"] for event in successes]
    run_times = [
        event["Task Metrics"]["Executor Run Time"]
        for event in task_ends
        if event["Task End Reason"]["Reason"] in _RAN_TO_AN_END and event.get("Task Metrics")
    ]
    heap_peaks = [event.get("Task Executor Metrics", {}).get("JVMHeapMemory", 0) for event in task_ends]
    shuffle_reads = [
        metrics["Shuffle Read Metrics"]["Remote Bytes Read"] + metrics["Shuffle Read Metrics"]["Local Bytes Read"]
        for metrics in succeeded
    ]
    # An exchange's SQL metric "data size" counts the bytes of the rows it writes before compression, the room they
    # take again once a task reads them into memory; a broadcast's own "data size" never reaches a task end.
    shuffle_row_bytes = [
        int(accumulable["Update"])
        for event in successes
        for accumulable in event.get("Task Info", {}).get("Accumulables", [])
        if accumulable.get("Name") == "data size"
    ]
    failures = Counter(_failure_label(reason) for reason in reasons if reason["Reason"] not in _NOT_FAILED)

    metrics: Metrics = {}
    if failed_stages:
        metrics["failed_stage"] = _describe_stage(failed_stages[-1], task_ends)
    metrics["stage_attempts_failed"] = len(failed_stages)
    metrics["tasks_succeeded"] = sum(reason["Reason"] == "Success" for reason in reasons)
    metrics["tasks_failed"] = sum(failures.values())
    metrics["tasks_killed"] = sum(reason["Reason"] == "TaskKilled" for reason in reasons)
    if failures:
        metrics["task_failure_reasons"] = "; ".join(f"{label} x{count}" for label, count in failures.most_common())
    metrics["executors_lost"] = sum(event["Event"] == "SparkListenerExecutorRemoved" for event in events)
    if run_times:
        metrics["task_run_time_median_ms"] = statistics.median_low(run_times)
        metrics["task_run_time_max_ms"] = max(run_times)
    if measured:
        metrics["jvm_gc_time_ms"] = sum(task["JVM GC Time"] for task in measured)
        metrics["peak_execution_memory_task_max_bytes"] = max(task["Peak Execution Memory"] for task in measured)
        metrics["memory_spilled_bytes"] = sum(task["Memory Bytes Spilled"] for task in measured)
        metrics["disk_spilled_bytes"] = sum(task["Disk Bytes Spilled"] for task in measured)
    if max(heap_peaks, default=0) > 0:
        metrics["executor_jvm_heap_peak_bytes"] = max(heap_peaks)
    if succeeded:
        metrics["shuffle_write_bytes"] = sum(
            task["Shuffle Write Metrics"]["Shuffle Bytes Written"] for task in succeeded
        )
        if shuffle_row_bytes:
            metrics["shuffle_write_uncompressed_bytes"] = sum(shuffle_row_bytes)
        metrics["shuffle_read_bytes"] = sum(shuffle_reads)
        if reads := [read for read in shuffle_reads if read > 0]:
            metrics["shuffle_read_task_median_bytes"] = statistics.median_low(reads)
            metrics["shuffle_read_task_max_bytes"] = max(reads)
        metrics["result_size_bytes"] = sum(task["Result Size"] for task in succeeded)
    if join_strategy := _join_strategy(events):
        metrics["join_strategy"] = join_strategy
    return metrics
