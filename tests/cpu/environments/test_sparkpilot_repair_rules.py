#!/usr/bin/env python
"""SparkPilot's rule baseline: each rule sets a value set_config takes, ``find_repair`` takes the first rule whose
signal its line of the report carries and whose value the config lacks, an executor memory no higher than the budget,
each turn and answer follows from the request's messages alone, and a cut tool result raises. On the replay backend the
rules fix or escalate every training row that starts from a failure within its memory budget with no code rewrite,
first by the change its failure calls for or, when no rule has one, an unchanged rerun; they fix every row whose budget
is the largest memory, escalate every row no change within its budget fixes, and answer that no rerun has succeeded
when one is refused; an unchanged rerun fixes no config failure whose cell records no success."""

import inspect
import json
import re

import pytest

from halo.environments.episodes.episode_keys import COMPLETED_KEY, REWARD_COMPONENTS_KEY
from halo.environments.episodes.messages import truncate_text
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY, read_trajectories_jsonl
from halo.environments.tasks.sparkpilot import SPARK_OUTCOME_KEY, SparkPilotEnvironment, sparkpilot_score
from halo.environments.tasks.sparkpilot_service.client import (
    CONFIG_OPTIONS,
    REPLAY_PATHS,
    TRAIN_PATH,
    ReplayTable,
    build_environment,
    parse_job_id,
)
from halo.environments.tools.definitions import TOOL_ERROR_PREFIX
from halo.rewards.terms import OBJECTIVE_REWARD_KEY
from scripts.environments.sparkpilot import scripted_episodes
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
# A Java stack trace, which makes a report or an error longer than the summary.
TRACE = ("  at org.apache.spark.scheduler.DAGScheduler.failJobAndIndependentStages(DAGScheduler.scala:2898)",) * 8
GET_SUMMARY = ("get_summary", {})
RERUN = ("rerun", {})
# The rules' answer once the last rerun failed and they have no change left to try.
NOT_FIXED = "The job is not fixed: the last rerun still fails and the rules have no change left to try."
# An executor-memory budget above OPEN's memory and below the memory rule's value.
BUDGET = "1g"
# The last resort's change as the rules' answer names it.
LAST_RESORT_CHANGE = (
    f"{THRESHOLD} = -1, because the failure before this change left no rule a change to make and the episode's one "
    "unchanged rerun was spent, so broadcast joins were turned off"
)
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


# A config that holds the memory rule's value already, so an executor's OutOfMemoryError leaves that rule no change.
HELD_MEMORY = OPEN | {MEMORY: _rule_repair(MEMORY).value}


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


def _summary(config, *lines, budget=None):
    """get_summary's result as the Spark service words it: the job's ``config``, its last run's ``lines`` and, when
    ``budget`` is given, its executor-memory budget."""
    stated = (
        f"Memory budget: {MEMORY} at most {budget}. If no code and config within it can make the job produce its "
        "correct result, call escalate."
    )
    return "\n".join(
        [
            "Job: agg_skew. Groups 4M rows by k, then counts and checksums the result.",
            "Code: original",
            "Current config:",
            *(f"  {key} = {value}" for key, value in config.items()),
            "Last run (initial run):",
            *(f"  {line}" for line in lines),
            "Reruns used: 0 of 8.",
            *([stated] if budget else []),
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
        # Near misses: an executor's OutOfMemoryError of another kind carries the signal, and a line that names a
        # rule's setting or subject without its signal does not.
        (("Executor log: java.lang.OutOfMemoryError: GC overhead limit exceeded",), MEMORY),
        (("Error: org.apache.spark.SparkException: Serialized results exceed spark.driver.maxResultSize",), None),
        (("Error: org.apache.spark.SparkException: Could not execute broadcast in 300 secs.",), None),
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


@pytest.mark.parametrize("budget", CONFIG_OPTIONS[MEMORY][2][1:])
def test_find_repair_raises_the_executor_memory_no_higher_than_the_budget(budget):
    repair = find_repair(_rerun_result(FAILED, LOST, HEAP), OPEN, budget)
    assert (repair.key, repair.value, repair.cause) == (MEMORY, budget, _rule_repair(MEMORY).cause)


def test_find_repair_passes_over_the_memory_rule_once_the_config_holds_the_budget_and_no_other_rule_is_capped():
    report = _rerun_result(FAILED, RESULTS, HEAP)
    assert find_repair(report, OPEN, OPEN[MEMORY]) == _rule_repair(RESULT_SIZE)
    assert find_repair(report, OPEN | {RESULT_SIZE: _rule_repair(RESULT_SIZE).value}, OPEN[MEMORY]) is None


def _calls(messages):
    """Each tool call of ``messages`` as its name and arguments."""
    return [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for message in messages
        if message["role"] == "assistant"
        for call in message.get("tool_calls") or ()
    ]


def _play_rules(summary, runs, refusals=None, max_observation_chars=0):
    """The rules' episode against a Spark service whose get_summary returns ``summary``, whose set_config takes every
    value and whose reruns report the lines of ``runs`` in turn, but which answers each call of a tool ``refusals``
    names with the tool error it maps that tool to, each result cut to ``max_observation_chars`` as the environment
    cuts it unless that is 0: its messages, the task first, up to the answer or an escalation, which ends the episode.
    Fails when the rules still call a tool at the environment's turn limit."""
    messages = [{"role": "user", "content": "The Spark job failed. Fix it."}]
    runs, refusals = list(runs), refusals or {}
    for _ in range(SparkPilotEnvironment.DEFAULT_MAX_TURNS):
        text, calls = resolve_repair_turn(messages)
        messages.append({"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})})
        if not calls:
            return messages
        (call,) = calls
        name, arguments = call["function"]["name"], json.loads(call["function"]["arguments"])
        if name in refusals:
            result = refusals[name]
        elif name == "get_summary":
            result = summary
        elif name == "set_config":
            result = f"Set {arguments['key']} = {arguments['value']}. It takes effect on the next rerun."
        elif name == "rerun":
            result = _rerun_result(*runs.pop(0))
        elif name == "escalate":
            result = "Escalated to the on-call engineer with your reason. The episode ends here."
        else:
            raise AssertionError(f"the rules called {name}")
        if max_observation_chars:
            result = truncate_text(result, max_observation_chars)
        messages.append({"role": "tool", "content": result, "name": name, "tool_call_id": call["id"]})
        if name == "escalate":
            return messages
    pytest.fail(
        f"the rules still call a tool after {SparkPilotEnvironment.DEFAULT_MAX_TURNS} turns: {_calls(messages)}"
    )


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


@pytest.mark.parametrize("lines", [(LOST,), (HEAP,)], ids=["no signal", "a signal whose value the config holds"])
def test_a_failure_no_rule_has_a_change_for_is_rerun_unchanged_and_its_success_pointed_to_a_transient_fault(lines):
    messages = _play_rules(_summary(HELD_MEMORY, FAILED, *lines), [(SUCCEEDED,)])
    assert _calls(messages) == [GET_SUMMARY, RERUN]
    assert messages[-1]["content"] == (
        "No rule had a change to make for the first run's report, and a rerun with no change succeeded, which points "
        "to a transient fault."
    )


@pytest.mark.parametrize("lines", [(TIMEOUT,), (HEAP,)], ids=["no signal", "a signal whose value the config holds"])
def test_an_unchanged_rerun_that_fails_again_takes_the_last_resort_which_the_answer_names(lines):
    messages = _play_rules(_summary(HELD_MEMORY, FAILED, *lines), [(FAILED, *lines), (SUCCEEDED,)])
    assert _calls(messages) == [GET_SUMMARY, RERUN, _set_call(LAST_RESORT), RERUN]
    assert messages[-1]["content"] == f"The last rerun succeeded after these config changes: {LAST_RESORT_CHANGE}."


def test_the_answer_names_a_rules_change_after_the_last_resort_whose_cause_reads_as_the_failure_before_it():
    memory = _rule_repair(MEMORY)
    messages = _play_rules(_summary(OPEN, FAILED, LOST), [(FAILED, LOST), (FAILED, LOST, HEAP), (SUCCEEDED,)])
    assert _calls(messages) == [GET_SUMMARY, RERUN, _set_call(LAST_RESORT), RERUN, _set_call(memory), RERUN]
    assert messages[-1]["content"] == (
        f"The last rerun succeeded after these config changes: {LAST_RESORT_CHANGE}; {MEMORY} = {memory.value}, "
        f"because {memory.cause}."
    )


def test_a_repaired_run_that_fails_on_no_named_cause_is_rerun_unchanged_before_the_last_resort():
    messages = _play_rules(_summary(OPEN, FAILED, LOST, HEAP), [(FAILED, LOST), (FAILED, LOST), (SUCCEEDED,)])
    memory, last_resort = _set_call(_rule_repair(MEMORY)), _set_call(LAST_RESORT)
    assert _calls(messages) == [GET_SUMMARY, memory, RERUN, RERUN, last_resort, RERUN]


def test_the_rules_read_only_the_last_runs_report_so_a_signal_only_an_earlier_report_carried_is_not_acted_on():
    """The summary carries the maxResultSize error and an executor's OutOfMemoryError; the rerun after the
    maxResultSize change fails with neither."""
    messages = _play_rules(_summary(OPEN, FAILED, RESULTS, HEAP), [(FAILED, LOST), (SUCCEEDED,)])
    assert _calls(messages) == [GET_SUMMARY, _set_call(_rule_repair(RESULT_SIZE)), RERUN, RERUN]


def test_the_unchanged_rerun_is_spent_once_per_episode_so_a_failure_after_a_change_takes_the_last_resort_at_once():
    """The unchanged rerun comes first here, and a rule's change after it leaves the episode none to spend again."""
    messages = _play_rules(_summary(OPEN, FAILED, LOST), [(FAILED, LOST, HEAP), (FAILED, LOST), (SUCCEEDED,)])
    memory, last_resort = _set_call(_rule_repair(MEMORY)), _set_call(LAST_RESORT)
    assert _calls(messages) == [GET_SUMMARY, RERUN, memory, RERUN, last_resort, RERUN]


@pytest.mark.parametrize("lines", [(LOST,), (HEAP,)], ids=["no signal", "a signal whose value the config holds"])
def test_the_job_is_given_up_once_the_last_resort_failed_too(lines):
    messages = _play_rules(_summary(HELD_MEMORY, FAILED, *lines), [(FAILED, *lines), (FAILED, *lines)])
    assert _calls(messages) == [GET_SUMMARY, RERUN, _set_call(LAST_RESORT), RERUN]
    assert messages[-1]["content"] == NOT_FIXED


def test_under_a_budget_the_memory_rule_raises_the_memory_to_the_budget_and_the_answer_names_it():
    messages = _play_rules(_summary(OPEN, FAILED, LOST, HEAP, budget=BUDGET), [(SUCCEEDED,)])
    assert _calls(messages) == [GET_SUMMARY, ("set_config", {"key": MEMORY, "value": BUDGET}), RERUN]
    assert f"{MEMORY} = {BUDGET}, because {_rule_repair(MEMORY).cause}" in messages[-1]["content"]


def test_under_a_budget_the_rules_escalate_where_they_would_answer_that_the_job_is_not_fixed():
    """The memory at the budget leaves the memory rule no change, so the unchanged rerun and the last resort follow."""
    messages = _play_rules(_summary(OPEN, FAILED, LOST, HEAP, budget=BUDGET), [(FAILED, LOST, HEAP)] * 3)
    reason = f"Within the memory budget of {BUDGET}: {NOT_FIXED}"
    raised = ("set_config", {"key": MEMORY, "value": BUDGET})
    escalation = ("escalate", {"reason": reason})
    assert _calls(messages) == [GET_SUMMARY, raised, RERUN, RERUN, _set_call(LAST_RESORT), RERUN, escalation]
    assert messages[-2]["content"] == ""


def test_the_last_resort_is_never_taken_when_the_config_already_holds_it():
    messages = _play_rules(_summary(OPEN | {THRESHOLD: LAST_RESORT.value}, FAILED, LOST), [(FAILED, LOST)])
    assert _calls(messages) == [GET_SUMMARY, RERUN]
    assert messages[-1]["content"] == NOT_FIXED


def test_the_longest_path_the_rules_take_stays_inside_the_environments_default_turn_and_rerun_budgets():
    """The unchanged rerun, then the last resort, which makes the broadcast rule's change, then the other two rules'
    changes: each comes at most once an episode, so no episode holds more calls. ``_play_rules`` fails past the
    default turn limit."""
    repairs = [LAST_RESORT, _rule_repair(RESULT_SIZE), _rule_repair(MEMORY)]
    messages = _play_rules(
        _summary(OPEN, FAILED, LOST), [(FAILED, LOST), (FAILED, RESULTS), (FAILED, HEAP), (SUCCEEDED,)]
    )
    calls = _calls(messages)
    assert calls == [GET_SUMMARY, RERUN, *(call for repair in repairs for call in (_set_call(repair), RERUN))]
    changes = "; ".join(f"{repair.key} = {repair.value}, because {repair.cause}" for repair in repairs)
    assert messages[-1]["content"] == f"The last rerun succeeded after these config changes: {changes}."
    assert calls.count(RERUN) <= inspect.signature(build_environment).parameters["max_reruns"].default


@pytest.mark.parametrize(("refused", "made"), [("get_summary", 1), ("set_config", 2), ("rerun", 3)])
def test_a_call_answered_by_a_tool_error_ends_the_episode_on_the_answer_that_quotes_it(refused, made):
    refusal = f"{TOOL_ERROR_PREFIX}the Spark service refused this {refused} call"
    messages = _play_rules(_summary(OPEN, FAILED, LOST, HEAP), [], {refused: refusal})
    assert _calls(messages) == [GET_SUMMARY, _set_call(_rule_repair(MEMORY)), RERUN][:made]
    assert messages[-1]["content"] == f'No rerun has succeeded: the {refused} call returned "{refusal}".'


@pytest.mark.parametrize("key", [MEMORY, RESULT_SIZE, THRESHOLD])
def test_a_summary_that_lists_no_value_for_a_key_the_rules_read_raises_naming_it(key):
    listed = {name: value for name, value in OPEN.items() if name != key}
    refusal = rf"lists no value for {re.escape(key)}, which the repair rules read"
    with pytest.raises(RuntimeError, match=refusal) as raised:
        _play_rules(_summary(listed, FAILED, LOST), [(SUCCEEDED,)])
    assert "update _CONFIG_LINE" in str(raised.value)


def _cut_refusal(name):
    return re.escape(f"the {name} call's result was cut to the environment's max_observation_chars")


def test_a_summary_cut_after_its_config_block_raises_naming_the_call_and_max_observation_chars():
    """Every config line is whole, but the cut drops the lines of the last run that the rules read."""
    summary = _summary(OPEN, FAILED, LOST, HEAP)
    with pytest.raises(RuntimeError, match=_cut_refusal("get_summary")) as raised:
        _play_rules(summary, [(SUCCEEDED,)], max_observation_chars=summary.index("Last run ("))
    assert "raise max_observation_chars" in str(raised.value)


def test_a_rerun_report_cut_to_max_observation_chars_raises_naming_the_call():
    summary = _summary(OPEN, FAILED, LOST, HEAP)
    with pytest.raises(RuntimeError, match=_cut_refusal("rerun")) as raised:
        _play_rules(summary, [(FAILED, LOST, *TRACE)], max_observation_chars=len(summary))
    assert "raise max_observation_chars" in str(raised.value)


def test_a_tool_error_cut_to_max_observation_chars_raises_naming_the_call_instead_of_being_quoted():
    summary = _summary(OPEN, FAILED, LOST, HEAP)
    error = "\n".join([f"{TOOL_ERROR_PREFIX}The Spark service could not start the job.", *TRACE])
    with pytest.raises(RuntimeError, match=_cut_refusal("rerun")):
        _play_rules(summary, [], {"rerun": error}, max_observation_chars=len(summary))


@pytest.fixture(scope="module")
def train_rows():
    """The training rows that start from a failure, which the rules repair; a slow start already runs correctly."""
    with open(TRAIN_PATH, encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    failures = [row for row in rows if row["task"] == "failure"]
    assert 0 < len(failures) < len(rows)
    return failures


@pytest.fixture(scope="module")
def table():
    return ReplayTable.from_files(REPLAY_PATHS)


def _start(table, row):
    """The recorded run ``row`` starts from."""
    return table.by_record[parse_job_id(row["spark_job_id"])[0]]


@pytest.fixture(scope="module")
def failures(train_rows, table):
    """The failure each training row's first run hit, as the replay table records it, by row id."""
    return {row["spark_job_id"]: _start(table, row)["failure_type"] for row in train_rows}


@pytest.fixture(scope="module")
def budgets(train_rows):
    """Each training row's executor-memory budget, by row id."""
    budgets = {row["spark_job_id"]: parse_job_id(row["spark_job_id"])[1] for row in train_rows}
    assert None not in budgets.values()
    return budgets


def _write_rows(path, rows):
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    return path


def _record_episodes(dataset, policy, trajectories, env_kwargs=REPLAY):
    """The episodes ``scripted_episodes.py`` records under ``policy`` on every row of ``dataset`` with the environment
    options ``env_kwargs``, by row id; its meta line names the policy."""
    argv = ["--dataset", str(dataset), "--policy", policy, "--start", "any", "--num_examples", "0"]
    argv += ["--env_kwargs", json.dumps(env_kwargs), "--save_trajectories", str(trajectories)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(scripted_episodes, "configure_cli_logging", lambda: None)
        scripted_episodes.main(argv)
    meta, records = read_trajectories_jsonl(str(trajectories))
    assert meta["scripted_policy"] == policy
    return {record["id"]: record for record in records}


@pytest.fixture(scope="module")
def rules_episodes(train_rows, tmp_path_factory):
    """The rules' episode of every training row on the replay backend, by row id."""
    directory = tmp_path_factory.mktemp("rules")
    return _record_episodes(
        _write_rows(directory / "rows.jsonl", train_rows), "rules", directory / "trajectories.jsonl"
    )


def _assert_fixed_or_escalated_without_a_rewrite(record, failure, memory_at_budget):
    """The rules' episode ended with its job fixed or escalated, and was graded on that, by calls that never rewrite
    its code and that the Spark service all took, so never set the memory past the budget; the first after the summary
    is the change ``failure`` calls for or, when no rule names ``failure`` or the memory it calls for is at the budget
    already, an unchanged rerun."""
    assert record[GENERATION_ERROR_KEY] is None
    info = record["info"]
    outcome = info[SPARK_OUTCOME_KEY]
    assert info[COMPLETED_KEY] and outcome["final_correct"] != outcome["escalated"]
    assert info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == pytest.approx(sparkpilot_score(outcome))
    results = [message["content"] for message in record["messages"] if message["role"] == "tool"]
    assert not any(result.startswith(TOOL_ERROR_PREFIX) for result in results)
    calls = _calls(record["messages"])
    assert {name for name, _ in calls} <= {"get_summary", "set_config", "rerun", "escalate"}
    first_change = FIRST_CHANGE.get(failure)
    if first_change == MEMORY and memory_at_budget:
        first_change = None
    name, arguments = calls[1]
    assert (name, arguments.get("key")) == (("rerun", None) if first_change is None else ("set_config", first_change))


def test_the_rules_fix_or_escalate_every_training_row_within_its_budget(
    train_rows, table, failures, budgets, rules_episodes, subtests
):
    assert list(rules_episodes) == [row["spark_job_id"] for row in train_rows]
    # The rows hold every failure a rule names and at least one no rule names.
    assert set(FIRST_CHANGE) < set(failures.values())
    for row in train_rows:
        row_id = row["spark_job_id"]
        with subtests.test(row_id):
            at_budget = _start(table, row)["config"][MEMORY] == budgets[row_id]
            _assert_fixed_or_escalated_without_a_rewrite(rules_episodes[row_id], failures[row_id], at_budget)


def test_the_rules_fix_every_training_row_whose_budget_is_the_largest_memory(budgets, rules_episodes):
    largest = CONFIG_OPTIONS[MEMORY][2][-1]
    outcomes = [rules_episodes[row_id]["info"][SPARK_OUTCOME_KEY] for row_id, b in budgets.items() if b == largest]
    assert outcomes and all(outcome["final_correct"] for outcome in outcomes)


def test_the_rules_escalate_every_row_no_change_within_its_budget_fixes_and_others_only_after_heap_failures(
    failures, rules_episodes
):
    """An executor out of heap at the budget is the one failure the rules give up on that a change they never make,
    such as fewer cores, more partitions or a rewrite, can fix."""
    outcomes = {row_id: record["info"][SPARK_OUTCOME_KEY] for row_id, record in rules_episodes.items()}
    unfixable = [outcome for outcome in outcomes.values() if not outcome["fixable"]]
    assert unfixable and all(outcome["escalated"] for outcome in unfixable)
    escalated = {row_id for row_id, outcome in outcomes.items() if outcome["escalated"]}
    assert {failures[row_id] for row_id in escalated} == {"executor_oom"}


def test_a_rerun_past_the_rerun_budget_ends_the_episode_on_the_answer_that_quotes_its_refusal(
    train_rows, rules_episodes, tmp_path, subtests
):
    """Under a budget of one rerun, the training rows the rules fix only on a later rerun."""
    outcomes = {row_id: record["info"][SPARK_OUTCOME_KEY] for row_id, record in rules_episodes.items()}
    rows = [
        row
        for row in train_rows
        if outcomes[row["spark_job_id"]]["final_correct"] and outcomes[row["spark_job_id"]]["reruns"] > 1
    ]
    assert rows
    dataset = _write_rows(tmp_path / "rows.jsonl", rows)
    episodes = _record_episodes(dataset, "rules", tmp_path / "budget.jsonl", REPLAY | {"max_reruns": 1})
    assert list(episodes) == [row["spark_job_id"] for row in rows]
    for row_id, record in episodes.items():
        with subtests.test(row_id):
            info = record["info"]
            assert record[GENERATION_ERROR_KEY] is None and info[COMPLETED_KEY]
            assert (info[SPARK_OUTCOME_KEY]["final_correct"], info[SPARK_OUTCOME_KEY]["reruns"]) == (False, 1)
            assert info[REWARD_COMPONENTS_KEY][OBJECTIVE_REWARD_KEY] == 0
            *_, refusal, answer = [message["content"] for message in record["messages"]]
            assert refusal.startswith(TOOL_ERROR_PREFIX)
            assert answer == f'No rerun has succeeded: the rerun call returned "{refusal}".'


def test_a_summary_cut_to_max_observation_chars_ends_the_episode_as_a_generation_error_naming_it(
    train_rows, tmp_path, subtests
):
    """On the first training row of each job, at a cap past the summary's config block and short of its end."""
    cap = 1000
    first_of_job = {}
    for row in train_rows:
        first_of_job.setdefault(row["job"], row)
    rows = list(first_of_job.values())
    dataset = _write_rows(tmp_path / "rows.jsonl", rows)
    episodes = _record_episodes(dataset, "rules", tmp_path / "cut.jsonl", REPLAY | {"max_observation_chars": cap})
    assert list(episodes) == [row["spark_job_id"] for row in rows]
    for row_id, record in episodes.items():
        with subtests.test(row_id):
            assert _calls(record["messages"]) == [GET_SUMMARY]
            (summary,) = [message["content"] for message in record["messages"] if message["role"] == "tool"]
            assert len(summary) > cap and all(f"\n  {key} = " in summary for key in (MEMORY, RESULT_SIZE, THRESHOLD))
            assert record[GENERATION_ERROR_KEY].startswith("RuntimeError: the get_summary call's result was cut")
            assert "max_observation_chars" in record[GENERATION_ERROR_KEY]
            assert record["reward"] is None


def _starting_cell(table, row):
    """The recorded runs of the code and config ``row``'s first run ran, which a rerun with no change replays."""
    record = _start(table, row)
    return table.by_cell[(record["job"], record.get("rewrite") or "none", record["cell_id"])]


def test_an_unchanged_rerun_fixes_no_config_failure_whose_starting_cell_records_no_successful_run(
    train_rows, table, tmp_path, subtests
):
    configs = [row for row in train_rows if row["fault"] == "none"]
    rows = [row for row in configs if all(run["status"] != "success" for run in _starting_cell(table, row))]
    # The rows a recorded success could fix are left out, and they are few: under one in a hundred.
    assert len(configs) * 0.99 < len(rows) < len(configs)
    episodes = _record_episodes(_write_rows(tmp_path / "rows.jsonl", rows), "rerun", tmp_path / "rerun.jsonl")
    assert list(episodes) == [row["spark_job_id"] for row in rows]
    for row_id, record in episodes.items():
        with subtests.test(row_id):
            outcome = record["info"][SPARK_OUTCOME_KEY]
            assert record["info"][COMPLETED_KEY] and outcome["reruns"] == 1
            assert not outcome["final_correct"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
