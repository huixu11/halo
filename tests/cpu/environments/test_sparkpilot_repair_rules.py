#!/usr/bin/env python
"""SparkPilot's rule baseline: each rule sets a value set_config takes, ``find_repair`` takes the first rule whose
signal its line of the report carries and whose value the config lacks, each turn follows from the request's messages
alone, and played through the environment on the replay backend the rules fix every training row by config changes
alone, first the change the replay table's failure calls for, where an unchanged rerun fixes no config failure."""

import json
import re

import pytest

from halo.environments.episodes.episode_keys import COMPLETED_KEY, REWARD_COMPONENTS_KEY
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY, read_trajectories_jsonl
from halo.environments.tasks.sparkpilot import SPARK_OUTCOME_KEY, sparkpilot_score
from halo.environments.tasks.sparkpilot_service.client import CONFIG_OPTIONS, REPLAY_PATHS, TRAIN_PATH, ReplayTable
from halo.environments.tools.definitions import TOOL_ERROR_PREFIX
from halo.rewards.terms import OBJECTIVE_REWARD_KEY
from scripts.environments.sparkpilot import scripted_episodes
from scripts.environments.sparkpilot.episode_run import select_rows
from scripts.environments.sparkpilot.repair_rules import LAST_RESORT, REPAIR_RULES, find_repair, resolve_repair_turn

REPLAY = {"backend": "replay"}
MEMORY = "spark.executor.memory"
RESULT_SIZE = "spark.driver.maxResultSize"
THRESHOLD = "spark.sql.autoBroadcastJoinThreshold"
# A config no rule has repaired yet.
OPEN = {MEMORY: "512m", RESULT_SIZE: "64m", THRESHOLD: "512m"}
# Lines of a run's report as the Spark service words them.
FAILED = "FAILED after 4.4s"
SUCCEEDED = "SUCCEEDED in 9.1s, 1000000 output rows, checksum 3f2a9c"
BROADCAST = (
    "Error: org.apache.spark.SparkException: Not enough memory to build and broadcast the table to all worker nodes."
)
RESULTS = (
    "Error: org.apache.spark.SparkException: Job aborted due to stage failure: Total size of serialized results of 2 "
    "tasks (91.5 MiB) is bigger than spark.driver.maxResultSize (64.0 MiB)"
)
HEAP = "Executor log: java.lang.OutOfMemoryError: Java heap space"
LOST = "Error: org.apache.spark.SparkException: Job aborted: ExecutorLostFailure (executor 0 exited)"
TIMEOUT = "Error: timeout after 300s in phase=running"
GET_SUMMARY = ("get_summary", {})
RERUN = ("rerun", {})
# The config change the rules make first on a row whose first run hit this failure, as the replay table names it; on
# any other row they first rerun the job unchanged.
FIRST_CHANGE = {"executor_oom": MEMORY, "driver_max_result_size": RESULT_SIZE, "broadcast_oom_driver": THRESHOLD}


def _size_bytes(size):
    """A Spark size such as 512m or 2g, in bytes."""
    number, unit = re.fullmatch(r"(\d+)([mg])", size).groups()
    return int(number) * {"m": 2**20, "g": 2**30}[unit]


def _rule_repair(key):
    """The repair of the one rule that sets ``key``."""
    (repair,) = [rule.repair for rule in REPAIR_RULES if rule.repair.key == key]
    return repair


def test_every_repair_sets_a_value_set_config_takes():
    repairs = [*(rule.repair for rule in REPAIR_RULES), LAST_RESORT]
    assert {repair.key for repair in repairs} == {MEMORY, RESULT_SIZE, THRESHOLD}
    for repair in repairs:
        _, _, choices = CONFIG_OPTIONS[repair.key]
        assert repair.value in choices, repair


@pytest.mark.parametrize("key", [RESULT_SIZE, MEMORY])
def test_a_size_rule_sets_the_largest_size_set_config_takes(key):
    _, _, choices = CONFIG_OPTIONS[key]
    assert _size_bytes(_rule_repair(key).value) == max(map(_size_bytes, choices))


def test_the_broadcast_rule_and_the_last_resort_turn_broadcast_joins_off():
    assert (_rule_repair(THRESHOLD).value, LAST_RESORT.key, LAST_RESORT.value) == ("-1", THRESHOLD, "-1")


def _rerun_result(*lines):
    """A rerun's result as the Spark service words it, ``lines`` after its head."""
    return "\n".join(["Rerun #1 with code original, spark.executor.memory=512m, spark.executor.cores=4:", *lines])


def _summary(config, *lines):
    """get_summary's result as the Spark service words it: the job's ``config`` and its last run's ``lines``."""
    return "\n".join(
        [
            "Job: agg_skew. Groups 4M rows by k, then counts and checksums the result.",
            "Code: original",
            "Current config:",
            *(f"  {key} = {value}" for key, value in config.items()),
            "Last run (initial run):",
            *(f"  {line}" for line in lines),
            "Reruns used: 0 of 8.",
        ]
    )


@pytest.mark.parametrize(
    ("lines", "key"),
    [
        ((BROADCAST,), THRESHOLD),
        ((RESULTS,), RESULT_SIZE),
        ((LOST, HEAP), MEMORY),
        ((RESULTS, HEAP), RESULT_SIZE),
        ((BROADCAST, HEAP), THRESHOLD),
        # A signal counts only in the line its rule reads.
        (("Error: java.lang.OutOfMemoryError: Java heap space",), None),
        (("Executor log: Not enough memory to build and broadcast the table",), None),
        ((LOST,), None),
        ((TIMEOUT,), None),
    ],
)
def test_find_repair_takes_the_first_rule_in_table_order_whose_signal_its_line_carries(lines, key):
    assert find_repair(_rerun_result(FAILED, *lines), OPEN) == (None if key is None else _rule_repair(key))


def test_find_repair_passes_over_a_rule_whose_value_the_config_already_holds():
    report = _rerun_result(FAILED, RESULTS, HEAP)
    sized = OPEN | {RESULT_SIZE: _rule_repair(RESULT_SIZE).value}
    assert find_repair(report, sized) == _rule_repair(MEMORY)
    assert find_repair(report, sized | {MEMORY: _rule_repair(MEMORY).value}) is None


def test_find_repair_reads_the_last_run_get_summary_lists_indented():
    assert find_repair(_summary(OPEN, FAILED, LOST, HEAP), OPEN) == _rule_repair(MEMORY)


def _play_rules(summary, runs):
    """The rules' episode against a Spark service whose get_summary returns ``summary``, whose set_config takes every
    value and whose reruns report the lines of ``runs`` in turn: its messages, the task first."""
    messages = [{"role": "user", "content": "The Spark job failed. Fix it."}]
    runs = list(runs)
    while True:
        text, calls = resolve_repair_turn(messages)
        messages.append({"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})})
        if not calls:
            return messages
        (call,) = calls
        name, arguments = call["function"]["name"], json.loads(call["function"]["arguments"])
        if name == "get_summary":
            result = summary
        elif name == "set_config":
            result = f"Set {arguments['key']} = {arguments['value']}. It takes effect on the next rerun."
        elif name == "rerun":
            result = _rerun_result(*runs.pop(0))
        else:
            raise AssertionError(f"the rules called {name}")
        messages.append({"role": "tool", "content": result, "name": name, "tool_call_id": call["id"]})


def _calls(messages):
    """Each tool call of ``messages`` as its name and arguments."""
    return [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for message in messages
        if message["role"] == "assistant"
        for call in message.get("tool_calls") or ()
    ]


def _set_call(repair):
    return ("set_config", {"key": repair.key, "value": repair.value})


def test_a_cause_a_rule_names_is_repaired_rerun_and_answered_with_its_change():
    memory = _rule_repair(MEMORY)
    messages = _play_rules(_summary(OPEN, FAILED, LOST, HEAP), [(SUCCEEDED,)])
    assert _calls(messages) == [GET_SUMMARY, _set_call(memory), RERUN]
    assert f"{MEMORY} = {memory.value}, because {memory.cause}" in messages[-1]["content"]


def test_causes_are_repaired_one_rerun_at_a_time_in_table_order_and_the_answer_names_each_in_turn():
    repairs = [_rule_repair(RESULT_SIZE), _rule_repair(MEMORY), _rule_repair(THRESHOLD)]
    messages = _play_rules(
        _summary(OPEN, FAILED, RESULTS, HEAP), [(FAILED, LOST, HEAP), (FAILED, BROADCAST), (SUCCEEDED,)]
    )
    assert _calls(messages) == [GET_SUMMARY, *(call for repair in repairs for call in (_set_call(repair), RERUN))]
    ids = [call["id"] for message in messages for call in message.get("tool_calls") or ()]
    assert len(set(ids)) == len(ids)
    answer = messages[-1]["content"]
    named = [answer.index(f"{repair.key} = {repair.value}, because {repair.cause}") for repair in repairs]
    assert named == sorted(named)


def test_a_failure_no_rule_names_is_rerun_unchanged_and_its_success_answered_as_a_transient_fault():
    messages = _play_rules(_summary(OPEN, FAILED, LOST), [(SUCCEEDED,)])
    assert _calls(messages) == [GET_SUMMARY, RERUN]
    answer = messages[-1]["content"]
    assert "transient fault, not on its config" in answer and "injected" not in answer


def test_an_unchanged_rerun_that_fails_again_takes_the_last_resort_which_the_answer_names():
    messages = _play_rules(_summary(OPEN, "TIMED OUT", TIMEOUT), [(FAILED, LOST), (SUCCEEDED,)])
    assert _calls(messages) == [GET_SUMMARY, RERUN, _set_call(LAST_RESORT), RERUN]
    answer = messages[-1]["content"]
    assert f"{THRESHOLD} = -1, because {LAST_RESORT.cause}" in answer
    assert _rule_repair(THRESHOLD).cause not in answer


def test_a_repaired_run_that_fails_on_no_named_cause_is_rerun_unchanged_before_the_last_resort():
    messages = _play_rules(_summary(OPEN, FAILED, LOST, HEAP), [(FAILED, LOST), (FAILED, LOST), (SUCCEEDED,)])
    memory, last_resort = _set_call(_rule_repair(MEMORY)), _set_call(LAST_RESORT)
    assert _calls(messages) == [GET_SUMMARY, memory, RERUN, RERUN, last_resort, RERUN]


def test_the_job_is_given_up_once_the_last_resort_failed_too():
    messages = _play_rules(_summary(OPEN, FAILED, LOST), [(FAILED, LOST), (FAILED, LOST)])
    assert _calls(messages) == [GET_SUMMARY, RERUN, _set_call(LAST_RESORT), RERUN]
    assert messages[-1]["content"].startswith("The job is not fixed")


def test_the_last_resort_is_never_taken_when_the_config_already_holds_it():
    messages = _play_rules(_summary(OPEN | {THRESHOLD: LAST_RESORT.value}, FAILED, LOST), [(FAILED, LOST)])
    assert _calls(messages) == [GET_SUMMARY, RERUN]
    assert messages[-1]["content"].startswith("The job is not fixed")


def test_a_call_answered_by_a_tool_error_raises_naming_the_call_and_its_result():
    messages = [{"role": "user", "content": "The Spark job failed. Fix it."}]
    _, (call,) = resolve_repair_turn(messages)
    result = f"{TOOL_ERROR_PREFIX}Spark service error: Unknown Spark job"
    messages += [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": result, "name": "get_summary", "tool_call_id": call["id"]},
    ]
    with pytest.raises(RuntimeError, match=re.escape(f"get_summary call came back as a tool error, {result!r}")):
        resolve_repair_turn(messages)


@pytest.fixture(scope="module")
def train_rows():
    with open(TRAIN_PATH, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


@pytest.fixture(scope="module")
def failures(train_rows):
    """The failure each training row's first run hit, as the replay table records it, by row id."""
    table = ReplayTable.from_files(REPLAY_PATHS)
    return {row["spark_job_id"]: table.by_record[row["spark_job_id"]]["failure_type"] for row in train_rows}


def _write_rows(path, rows):
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    return path


def _record_episodes(dataset, policy, trajectories):
    """The episodes ``scripted_episodes.py`` records under ``policy`` on every row of ``dataset`` on the replay
    backend, by row id; its meta line names the policy."""
    argv = ["--dataset", str(dataset), "--policy", policy, "--start", "any", "--num_examples", "0"]
    argv += ["--env_kwargs", json.dumps(REPLAY), "--save_trajectories", str(trajectories)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(scripted_episodes, "configure_cli_logging", lambda: None)
        scripted_episodes.main(argv)
    meta, records = read_trajectories_jsonl(str(trajectories))
    assert meta["scripted_policy"] == policy
    return {record["id"]: record for record in records}


def _assert_fixed_by_config(record, failure):
    """The rules' episode ended on their answer with its job fixed by config changes alone, the first of them the one
    ``failure`` calls for, and was graded on that fix."""
    assert record[GENERATION_ERROR_KEY] is None
    info = record["info"]
    outcome = info[SPARK_OUTCOME_KEY]
    assert info[COMPLETED_KEY] and outcome["final_correct"]
    assert info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == pytest.approx(sparkpilot_score(outcome))
    calls = _calls(record["messages"])
    assert {name for name, _ in calls} <= {"get_summary", "set_config", "rerun"}
    first_change = FIRST_CHANGE.get(failure)
    name, arguments = calls[1]
    assert (name, arguments.get("key")) == (("rerun", None) if first_change is None else ("set_config", first_change))


def _first_of_each_start(rows, failures):
    """The first of ``rows`` of each job, fault and failure its first run hit, in file order."""
    firsts = {}
    for row in rows:
        firsts.setdefault((row["job"], row["fault"], failures[row["spark_job_id"]]), row)
    return list(firsts.values())


def test_the_rules_fix_each_kind_of_start_by_the_change_its_failure_calls_for(
    train_rows, failures, tmp_path, subtests
):
    """Each job's first config failures, as a served run plays them, and the first row of each kind of start."""
    picked = {row["spark_job_id"] for row in select_rows(train_rows, 3) + _first_of_each_start(train_rows, failures)}
    rows = [row for row in train_rows if row["spark_job_id"] in picked]
    assert set(FIRST_CHANGE) < {failures[row["spark_job_id"]] for row in rows}
    episodes = _record_episodes(_write_rows(tmp_path / "rows.jsonl", rows), "rules", tmp_path / "rules.jsonl")
    assert list(episodes) == [row["spark_job_id"] for row in rows]
    for row_id, record in episodes.items():
        with subtests.test(row_id):
            _assert_fixed_by_config(record, failures[row_id])


def test_an_unchanged_rerun_fixes_none_of_the_config_failures_the_rules_fix(train_rows, tmp_path, subtests):
    rows = select_rows(train_rows, 3)
    episodes = _record_episodes(_write_rows(tmp_path / "rows.jsonl", rows), "rerun", tmp_path / "rerun.jsonl")
    assert list(episodes) == [row["spark_job_id"] for row in rows]
    for row_id, record in episodes.items():
        with subtests.test(row_id):
            outcome = record["info"][SPARK_OUTCOME_KEY]
            assert record["info"][COMPLETED_KEY] and outcome["reruns"] == 1
            assert not outcome["final_correct"]


def test_the_rules_fix_every_training_row(train_rows, failures, tmp_path, subtests):
    episodes = _record_episodes(TRAIN_PATH, "rules", tmp_path / "trajectories.jsonl")
    assert list(episodes) == [row["spark_job_id"] for row in train_rows]
    for row_id, record in episodes.items():
        with subtests.test(row_id):
            _assert_fixed_by_config(record, failures[row_id])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
