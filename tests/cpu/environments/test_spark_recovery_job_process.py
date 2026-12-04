"""The contract between the Spark recovery recorder and one job process: the command line round-trips to the job's
arguments, the output digest ignores row order and nothing else, and the result and event log are found back."""

import sys
from pathlib import Path

import pytest

from scripts.environments.spark_recovery.action_space import MEMORY_PARAMETER, RESULT_LIMIT_PARAMETER
from scripts.environments.spark_recovery.job_process import (
    EVENT_LOG_DIR,
    JOB_SCRIPT,
    RESULT_FILE,
    JobArguments,
    JobResult,
    build_job_command,
    find_event_log,
    find_job_result,
    output_digest,
    parse_job_arguments,
    save_job_result,
)
from scripts.environments.spark_recovery.scenarios import build_scenarios

ROWS = [(0, "region-0", 1250, None), (1, "region-1", 99, 2.5)]


def test_the_digest_counts_the_rows_and_ignores_only_their_order():
    digest = output_digest(ROWS)
    assert digest == "2:924831f5b280198bb4f83e33b65ef5b1", "a resumed recording digests as the runs before it did"
    assert output_digest(reversed(ROWS)) == digest
    assert output_digest([list(row) for row in ROWS]) == digest, "a Row digests as the tuple of its values"
    assert output_digest([*ROWS, ROWS[0]]).startswith("3:")
    assert output_digest([ROWS[0], ROWS[0]]) != output_digest([ROWS[0], ROWS[1]])
    assert output_digest([(1, "region-0", 1250, None), ROWS[1]]) != digest
    assert output_digest([]) == "0:" + "0" * 32


def test_the_job_command_round_trips_to_the_jobs_arguments(tmp_path):
    scenario = build_scenarios()[1]
    configuration = {MEMORY_PARAMETER: "512m", RESULT_LIMIT_PARAMETER: "64m"}
    command = build_job_command(scenario, configuration, tmp_path)
    assert command[:2] == [sys.executable, str(JOB_SCRIPT)]
    assert parse_job_arguments(command[2:]) == JobArguments(
        scenario.job, dict(scenario.parameters), configuration, tmp_path
    )


@pytest.mark.parametrize(
    ("argument", "value", "problem"),
    [
        ("--job", "word_count", "invalid choice: 'word_count'"),
        ("--parameters", "{rows: 12}", "is no JSON"),
        ("--configuration", '["spark.executor.memory", "1g"]', "is no JSON object"),
    ],
    ids=["unknown-job", "parameters-no-json", "configuration-no-object"],
)
def test_a_bad_job_argument_exits_naming_the_problem(capsys, argument, value, problem):
    arguments = {"--job": "driver_result", "--parameters": "{}", "--configuration": "{}", "--output_dir": "out"}
    arguments[argument] = value
    with pytest.raises(SystemExit):
        parse_job_arguments([item for pair in arguments.items() for item in pair])
    assert problem in capsys.readouterr().err


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "crashed"},
        {"elapsed_s": -0.5},
        {"elapsed_s": float("nan")},
        {"digest": None},
        {"exception_class": "org.apache.spark.SparkException"},
        {"status": "failed"},
        {"status": "failed", "digest": None, "exception_class": "org.apache.spark.SparkException"},
    ],
    ids=[
        "unknown-status",
        "negative-elapsed",
        "nan-elapsed",
        "success-without-digest",
        "success-with-exception",
        "failure-with-digest",
        "failure-without-text",
    ],
)
def test_a_result_off_its_status_is_refused(fields):
    success = {
        "status": "success",
        "elapsed_s": 24.8,
        "digest": "2:924831f5b280198bb4f83e33b65ef5b1",
        "exception_class": None,
        "exception_text": None,
        "event_log": None,
    }
    with pytest.raises(ValueError):
        JobResult(**{**success, **fields})


def test_a_saved_result_is_found_back_and_a_missing_one_is_none(tmp_path):
    assert find_job_result(tmp_path) is None
    result = JobResult(
        "failed", 11.2, None, "org.apache.spark.SparkException", "Job aborted due to stage failure", "events/app-1"
    )
    save_job_result(result, tmp_path)
    assert find_job_result(tmp_path) == result
    (tmp_path / RESULT_FILE).write_text('{"status": "success", "elapsed_s": 3.0}', encoding="utf-8")
    with pytest.raises(ValueError, match="holds no JobResult"):
        find_job_result(tmp_path)


def test_the_event_log_is_the_one_file_spark_wrote_finished_or_not(tmp_path):
    assert find_event_log(tmp_path) is None
    events = Path(tmp_path, EVENT_LOG_DIR)
    events.mkdir()
    assert find_event_log(tmp_path) is None
    (events / "app-20261203232822-0000.inprogress").write_text("{}\n", encoding="utf-8")
    assert find_event_log(tmp_path) == events / "app-20261203232822-0000.inprogress"
    (events / "app-20261203232822-0001").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holds 2 event logs"):
        find_event_log(tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
