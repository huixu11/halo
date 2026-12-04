"""The Spark recovery run metrics, read from trimmed real event logs: their values, their order, and that nothing in
them names a host, an application or a path."""

import json

import pytest

from scripts.environments.spark_recovery.event_log import parse_event_log
from tests.cpu.environments.spark_recovery_recordings import (
    BROADCAST_FAILURE_EVENTS,
    HASH_JOIN_FAILURE_EVENTS,
    SKEWED_FAILURE_EVENTS,
    SORT_MERGE_OVER_BROADCAST_PLAN,
)


def test_a_skewed_failure_reads_as_lost_executors_out_of_heap_tasks_and_spill():
    """Sums and extremes over the 17 lines by hand: run times 5119 6152 1227 3790 824 2320 3533 (successes and the
    two out-of-heap tasks), GC over every task with metrics, the killed one's 0 included."""
    assert parse_event_log(SKEWED_FAILURE_EVENTS) == {
        "failed_stage": "result stage, 5 tasks",
        "stage_attempts_failed": 3,
        "tasks_succeeded": 5,
        "tasks_failed": 5,
        "tasks_killed": 1,
        "task_failure_reasons": (
            "java.lang.OutOfMemoryError: Java heap space x2; executor lost: Command exited with code 52 x2; "
            "shuffle fetch failed x1"
        ),
        "executors_lost": 2,
        "task_run_time_median_ms": 3533,
        "task_run_time_max_ms": 6152,
        "jvm_gc_time_ms": 267 + 505 + 66 + 953 + 52 + 726 + 970,
        "peak_execution_memory_task_max_bytes": 0,
        "memory_spilled_bytes": 28376656 * 2 + 32570896 + 42007936 + 179593704,
        "disk_spilled_bytes": 5326631 + 5335574 + 6300802 + 11735884 + 41008410,
        "executor_jvm_heap_peak_bytes": 500119736,
        "shuffle_write_bytes": 8598902 + 8584250 + 8588186,
        "shuffle_read_bytes": 2306823 + 19075065,
        "shuffle_read_task_median_bytes": 2306823,
        "shuffle_read_task_max_bytes": 19075065,
        "result_size_bytes": 2473 + 2301 + 2387 + 98297 + 769177,
    }


def test_a_broadcast_failure_reads_as_its_join_and_its_result_volume():
    metrics = parse_event_log(BROADCAST_FAILURE_EVENTS)
    assert metrics == {
        "failed_stage": "result stage, 32 tasks",
        "stage_attempts_failed": 1,
        "tasks_succeeded": 3,
        "tasks_failed": 0,
        "tasks_killed": 1,
        "executors_lost": 0,
        "task_run_time_median_ms": 900,
        "task_run_time_max_ms": 1083,
        "jvm_gc_time_ms": 51 + 9 + 6,
        "peak_execution_memory_task_max_bytes": 0,
        "memory_spilled_bytes": 0,
        "disk_spilled_bytes": 0,
        "executor_jvm_heap_peak_bytes": 748700960,
        "shuffle_write_bytes": 0,
        "shuffle_read_bytes": 0,
        "result_size_bytes": 38476967 + 38477789 + 38476826,
        "join_strategy": "BroadcastHashJoin",
    }


def test_a_hash_join_failure_reads_as_its_shuffle_volume_before_and_after_compression():
    """Before compression, two map tasks wrote 18000000 bytes of sales rows each and two 45540000 bytes of padded
    records each; the shuffle bytes written count the same writes compressed. Each failure label is cut at 100
    characters."""
    out_of_memory = "org.apache.spark.memory.SparkOutOfMemoryError: [UNABLE_TO_ACQUIRE_MEMORY] Unable to acquire"
    assert parse_event_log(HASH_JOIN_FAILURE_EVENTS) == {
        "failed_stage": "shuffle map stage, 32 tasks",
        "stage_attempts_failed": 1,
        "tasks_succeeded": 4,
        "tasks_failed": 2,
        "tasks_killed": 1,
        "task_failure_reasons": f"{out_of_memory} 33554... x1; {out_of_memory} 16777... x1",
        "executors_lost": 0,
        "task_run_time_median_ms": 542,
        "task_run_time_max_ms": 1158,
        "jvm_gc_time_ms": 31 + 31 + 10 + 10 + 14 + 0 + 6,
        "peak_execution_memory_task_max_bytes": 0,
        "memory_spilled_bytes": 0,
        "disk_spilled_bytes": 0,
        "executor_jvm_heap_peak_bytes": 335325696,
        "shuffle_write_bytes": 8513712 + 8513675 + 666236 + 666831,
        "shuffle_write_uncompressed_bytes": 18000000 * 2 + 45540000 * 2,
        "shuffle_read_bytes": 0,
        "result_size_bytes": 1953 + 1910 + 1862 + 1819,
        "join_strategy": "ShuffledHashJoin",
    }


def test_the_join_strategy_is_the_plan_a_query_ran_not_the_one_it_started_from():
    update = {
        "Event": "org.apache.spark.sql.execution.ui.SparkListenerSQLAdaptiveExecutionUpdate",
        "executionId": 0,
        "physicalPlanDescription": SORT_MERGE_OVER_BROADCAST_PLAN,
    }
    lines = [BROADCAST_FAILURE_EVENTS[0], json.dumps(update)]
    assert parse_event_log(lines)["join_strategy"] == "SortMergeJoin", "the last plan wins, above its initial plan"


def test_a_log_with_no_task_end_reports_only_its_counts():
    assert parse_event_log([]) == {
        "stage_attempts_failed": 0,
        "tasks_succeeded": 0,
        "tasks_failed": 0,
        "tasks_killed": 0,
        "executors_lost": 0,
    }


def test_no_metric_names_a_host_an_application_or_a_path():
    oddities = {
        "Reason": "ExecutorLostFailure",
        "Loss Reason": "Lost executor 3 on 127.0.0.1:41234 at /tmp/spark-1f0c/app-20261203232822-0000",
    }
    event = json.loads(SKEWED_FAILURE_EVENTS[2])
    event["Task End Reason"] = oddities
    reasons = parse_event_log([json.dumps(event)])["task_failure_reasons"]
    assert reasons == "executor lost: Lost executor <id> on <host> at <path> x1"


def test_a_cut_last_line_is_dropped_only_from_a_log_that_may_be_truncated():
    cut = [*BROADCAST_FAILURE_EVENTS[:2], BROADCAST_FAILURE_EVENTS[2][:90]]
    assert parse_event_log(cut, may_be_truncated=True)["tasks_succeeded"] == 1
    with pytest.raises(ValueError, match="event log line 3 is no JSON event"):
        parse_event_log(cut)
    garbled_middle = [BROADCAST_FAILURE_EVENTS[1][:90], *BROADCAST_FAILURE_EVENTS[2:]]
    with pytest.raises(ValueError, match="event log line 1 is no JSON event"):
        parse_event_log(garbled_middle, may_be_truncated=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
