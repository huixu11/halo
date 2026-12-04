"""The Spark recovery error summary: a real failure's message line, scrubbed of what differs between runs, its deepest
cause kept, and the whole cut to a fixed length."""

import pytest

from scripts.environments.spark_recovery.error_text import ERROR_SUMMARY_MAX_CHARS, scrub_error_text, summarize_error
from tests.cpu.environments.spark_recovery_recordings import (
    EXECUTOR_LOST_TEXT,
    EXECUTOR_OOM_TEXT,
    FETCH_FAILED_TEXT,
    RESULT_SIZE_TEXT,
)

SPARK_EXCEPTION = "org.apache.spark.SparkException"


@pytest.mark.parametrize(
    ("text", "summary"),
    [
        (
            EXECUTOR_LOST_TEXT,
            "Job aborted due to stage failure: Task 1 in stage 2.0 failed 2 times, most recent failure: Lost task 1.1 "
            "in stage 2.0 (TID 21) (<host> executor <id>): ExecutorLostFailure (executor <id> exited caused by one of "
            "the running tasks) Reason: Command exited with code 52",
        ),
        (
            FETCH_FAILED_TEXT,
            "Job aborted due to stage failure: ResultStage 2 (collect at <path>) has failed the maximum allowable "
            "number of times: 2. Most recent failure reason: org.apache.spark.shuffle.MetadataFetchFailedException: "
            "Missing an output location for shuffle 0 partition 0",
        ),
        (
            RESULT_SIZE_TEXT,
            "Job aborted due to stage failure: Total size of serialized results of 5 tasks (77.9 MiB) is bigger than "
            "spark.driver.maxResultSize (64.0 MiB)",
        ),
        (
            EXECUTOR_OOM_TEXT,
            "Job aborted due to stage failure: Task 7 in stage 0.0 failed 2 times, most recent failure: Lost task 7.1 "
            "in stage 0.0 (TID 11) (<host> executor <id>): java.lang.OutOfMemoryError: Java heap space",
        ),
    ],
    ids=["executor-lost", "fetch-failed", "result-size", "out-of-heap-cause-already-named"],
)
def test_a_real_failure_summarizes_to_its_message_line_without_its_class_or_run_specific_tokens(text, summary):
    assert summarize_error(SPARK_EXCEPTION, text) == summary


@pytest.mark.parametrize(
    ("text", "scrubbed"),
    [
        (
            "http://127.0.0.1:49890/logPage/?appId=app-20261203232822-0000&executorId=0&logType=stdout",
            "http://<host>/logPage/?appId=<app-id>&executorId=0&logType=stdout",
        ),
        ("queryId 01a23e3c-e0e0-7f85-8fc3-8752433e6bcd ended at 1796340545646", "queryId <uuid> ended at <time>"),
        (
            "FetchFailed(BlockManagerId(1, 127.0.0.1, 41234, None), shuffleId=0, mapIndex=3)",
            "FetchFailed(BlockManagerId(<id>), shuffleId=0, mapIndex=3)",
        ),
        ("Lost executor 12 on localhost:7337 at 2026-12-03 23:28:22.536", "Lost executor <id> on <host> at <time>"),
        (
            "Unable to create local directory /tmp/spark-1f0c/blockmgr-01a23e3c-e0e0-7f85-8fc3-8752433e6bcd on port 4040",
            "Unable to create local directory <path> on port <port>",
        ),
        (
            "Total size of serialized results of 28 tasks (1027.5 MiB)",
            "Total size of serialized results of 28 tasks (1027.5 MiB)",
        ),
    ],
    ids=["log-url", "query-id-and-epoch-time", "block-manager", "host-port-and-time", "temp-path-and-port", "sizes"],
)
def test_scrubbing_replaces_ids_hosts_ports_times_and_paths_and_keeps_sizes(text, scrubbed):
    assert scrub_error_text(text, ERROR_SUMMARY_MAX_CHARS) == scrubbed
    assert scrub_error_text(text, 20) == scrubbed[:17] + "..."


def test_the_deepest_cause_follows_the_message_line():
    text = (
        f"{SPARK_EXCEPTION}: Job aborted due to stage failure: Task 0 in stage 3.0 failed 2 times\n"
        "\tat org.apache.spark.scheduler.DAGScheduler.abortStage(DAGScheduler.scala:4560)\n"
        "Caused by: java.io.IOException: No space left on device\n"
        "\tat java.base/java.io.FileOutputStream.writeBytes(Native Method)\n"
        "Caused by: java.lang.OutOfMemoryError: Java heap space\n"
        "\t... 12 more\n"
    )
    assert summarize_error(SPARK_EXCEPTION, text) == (
        "Job aborted due to stage failure: Task 0 in stage 3.0 failed 2 times Caused by: java.lang.OutOfMemoryError: "
        "Java heap space"
    )


def test_a_long_summary_is_cut_to_its_maximum_length():
    summary = summarize_error(SPARK_EXCEPTION, f"{SPARK_EXCEPTION}: Job aborted: {'stage failed; ' * 60}")
    assert len(summary) == ERROR_SUMMARY_MAX_CHARS
    assert summary.startswith("Job aborted: stage failed; ") and summary.endswith("...")


def test_an_empty_text_has_no_summary():
    with pytest.raises(ValueError, match="carries no text"):
        summarize_error(SPARK_EXCEPTION, " \n")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
