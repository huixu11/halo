"""The runbook baseline on the user messages of small replay tables: each rule's action on the evidence it reads, the
earlier of two matching rules answering, the default for evidence no rule knows, every answer over a table's items an
action within its budget, and the policy handing the runbook the user message alone."""

import pytest

from scripts.environments.spark_recovery import baselines, runbook
from scripts.environments.spark_recovery.action_space import ACTION_SPACE, MEMORY_PARAMETER, Escalate, Reconfigure
from scripts.environments.spark_recovery.items import Item, build_items
from scripts.environments.spark_recovery.prompts import build_messages, shown_run
from scripts.environments.spark_recovery.replay_table import ReplayTable, RunRecord
from scripts.environments.spark_recovery.runbook import runbook_action
from tests.cpu.environments.spark_recovery_tables import scenario

ERROR_CLASS = "org.apache.spark.SparkException"
ABORTED = "Job aborted due to stage failure: "
LOST_TASK = f"{ABORTED}Task 0 in stage 1.0 failed 2 times, most recent failure: Lost task 0.1 in stage 1.0 (TID 7): "
HEAP = f"{LOST_TASK}java.lang.OutOfMemoryError: Java heap space"
NO_MEMORY = (
    f"{LOST_TASK}org.apache.spark.memory.SparkOutOfMemoryError: [UNABLE_TO_ACQUIRE_MEMORY] Unable to acquire 33554432 "
    "bytes of memory, got 16025554."
)
DISK = f"{LOST_TASK}java.io.IOException: No space left on device"
FETCH = (
    f"{ABORTED}ShuffleMapStage 2 has failed the maximum allowable number of times: 2. Most recent failure reason: "
    "org.apache.spark.shuffle.MetadataFetchFailedException: Missing an output location for shuffle 0 partition 1"
)
UNREAD = f"{ABORTED}Exception while getting task result: java.lang.IllegalStateException: unread block data"
INDETERMINATE = f"{ABORTED}A shuffle map stage with indeterminate output was failed and retried."
# A task's hash table gets (budget - 300 MiB) * 0.075: 16,672,358.4 bytes at 512m and 56,937,676.8 at 1g. These
# shuffled bytes fit in 200 partitions at 512m (5,083,200 each) and in 32 at 1g (31,770,000 each), not in 32 at 512m.
SHUFFLED_BYTES = 1_016_640_000
# 60,000,000 bytes in each of 200 partitions: no partition count fits at 1g.
OVERSIZED_BYTES = 12_000_000_000


def _config(*values: str) -> dict[str, str]:
    """The configuration of ACTION_SPACE holding ``values`` in parameter order: executor memory, shuffle partitions,
    adaptive execution, broadcast threshold and the driver's result limit."""
    return dict(zip(ACTION_SPACE.parameters, values, strict=True))


def _over_limit(tasks: int, mebibytes: float, limit: str = "64.0 MiB") -> str:
    """The error of a driver taking the results of ``tasks`` tasks, ``mebibytes`` MiB, over its ``limit``."""
    return (
        f"{ABORTED}Total size of serialized results of {tasks} tasks ({mebibytes} MiB) is bigger than "
        f"spark.driver.maxResultSize ({limit})"
    )


def _table(evidence: dict[str, tuple[str, str | None, dict[str, object]]]) -> ReplayTable:
    """A table of ACTION_SPACE in which every run of each scenario of ``evidence`` ends with the status, error summary
    and metrics it maps the scenario to."""
    runs = [
        RunRecord(
            scenario_id, configuration, 0, status, 10.0, None if summary is None else ERROR_CLASS, summary, metrics
        )
        for scenario_id, (status, summary, metrics) in evidence.items()
        for configuration in ACTION_SPACE.configurations()
    ]
    return ReplayTable(ACTION_SPACE, [scenario(scenario_id) for scenario_id in evidence], runs)


def _message(start: dict[str, str], budget: str, summary: str | None, status: str = "failed", **metrics) -> str:
    """The user message of recovering ``start`` within ``budget`` from a run of ``status`` that reports error
    ``summary`` and ``metrics``."""
    table = _table({"job-1": (status, summary, metrics)})
    item = Item("job-1", start, budget)
    return build_messages(table, item, shown_run(table, item, 0))[1]["content"]


# One job per kind of evidence the rules read, and one whose evidence none of them knows; every run of a job fails
# alike, so each of its configurations starts an item at every budget it is within.
TABLE = _table(
    {
        "broadcast-1": ("failed", HEAP, {"join_strategy": "BroadcastHashJoin"}),
        "collect-1": ("failed", _over_limit(5, 75.6), {"failed_stage": "result stage, 96 tasks"}),
        "collect-2": ("failed", _over_limit(5, 77.9), {"failed_stage": "result stage, 16 tasks"}),
        "range-1": (
            "failed",
            _over_limit(33, 65.1),
            {"failed_stage": "result stage, 64 tasks", "join_strategy": "CartesianProduct"},
        ),
        "hash-1": (
            "failed",
            NO_MEMORY,
            {"join_strategy": "ShuffledHashJoin", "shuffle_write_uncompressed_bytes": SHUFFLED_BYTES},
        ),
        "merge-1": ("failed", FETCH, {"join_strategy": "SortMergeJoin"}),
        "skew-1": ("failed", HEAP, {"tasks_succeeded": 0}),
        "slow-1": ("timeout", None, {}),
    }
)


@pytest.mark.parametrize(
    ("index", "message", "action"),
    [
        pytest.param(
            0,
            _message(_config("512m", "4", "false", "10m", "64m"), "1g", HEAP, join_strategy="BroadcastHashJoin"),
            Reconfigure(_config("1g", "32", "false", "-1", "64m")),
            id="broadcast-outgrew-the-executors",
        ),
        pytest.param(
            0,
            _message(
                _config("512m", "200", "true", "512m", "64m"),
                "2g",
                _over_limit(3, 73.1),
                failed_stage="result stage, 8 tasks",
                join_strategy="BroadcastHashJoin",
            ),
            Reconfigure(_config("2g", "32", "true", "-1", "1g")),
            id="broadcast-outgrew-the-driver",
        ),
        pytest.param(
            1,
            _message(_config("1g", "32", "true", "-1", "1g"), "2g", UNREAD, failed_stage="result stage, 96 tasks"),
            Escalate(),
            id="driver-failed-at-the-largest-limit",
        ),
        pytest.param(
            1,
            _message(
                _config("512m", "4", "false", "-1", "64m"),
                "2g",
                _over_limit(5, 75.6),
                failed_stage="result stage, 96 tasks",
            ),
            Escalate(),
            id="results-projected-over-the-largest-limit",
        ),
        pytest.param(
            2,
            _message(
                _config("512m", "4", "false", "-1", "64m"),
                "1g",
                _over_limit(5, 77.9),
                failed_stage="result stage, 16 tasks",
            ),
            Reconfigure(_config("512m", "4", "false", "-1", "1g")),
            id="results-over-the-limit",
        ),
        pytest.param(
            2,
            _message(
                _config("1g", "200", "false", "-1", "64m"),
                "2g",
                _over_limit(33, 65.1),
                failed_stage="result stage, 64 tasks",
                join_strategy="CartesianProduct",
            ),
            Reconfigure(_config("1g", "200", "true", "10m", "1g")),
            id="cross-join-results-over-the-limit",
        ),
        pytest.param(
            3,
            _message(
                _config("512m", "4", "true", "-1", "64m"),
                "512m",
                NO_MEMORY,
                join_strategy="ShuffledHashJoin",
                shuffle_write_uncompressed_bytes=SHUFFLED_BYTES,
            ),
            Reconfigure(_config("512m", "200", "false", "-1", "64m")),
            id="hash-tables-fit-200-partitions",
        ),
        pytest.param(
            3,
            _message(
                _config("512m", "4", "true", "-1", "64m"),
                "1g",
                NO_MEMORY,
                join_strategy="ShuffledHashJoin",
                shuffle_write_uncompressed_bytes=SHUFFLED_BYTES,
            ),
            Reconfigure(_config("1g", "32", "false", "-1", "64m")),
            id="hash-tables-fit-32-partitions",
        ),
        pytest.param(
            3,
            _message(_config("512m", "32", "true", "10m", "64m"), "2g", NO_MEMORY, join_strategy="ShuffledHashJoin"),
            Reconfigure(_config("2g", "200", "false", "10m", "64m")),
            id="hash-join-shuffle-size-not-shown",
        ),
        pytest.param(
            3,
            _message(
                _config("512m", "200", "false", "-1", "64m"),
                "1g",
                NO_MEMORY,
                join_strategy="ShuffledHashJoin",
                shuffle_write_uncompressed_bytes=OVERSIZED_BYTES,
            ),
            Escalate(),
            id="hash-tables-fit-no-partition-count",
        ),
        pytest.param(
            4,
            _message(_config("512m", "4", "false", "-1", "64m"), "1g", FETCH, join_strategy="SortMergeJoin"),
            Reconfigure(_config("1g", "32", "false", "-1", "64m")),
            id="sort-merge-join-on-few-partitions",
        ),
        pytest.param(
            5,
            _message(_config("1g", "32", "false", "-1", "1g"), "1g", HEAP, join_strategy="SortMergeJoin"),
            Escalate(),
            id="out-of-memory-at-the-budget",
        ),
        pytest.param(
            5,
            _message(_config("512m", "200", "true", "-1", "1g"), "2g", HEAP, tasks_succeeded=0),
            Escalate(),
            id="aggregation-failed-before-a-task-finished",
        ),
        pytest.param(
            5,
            _message(
                _config("1g", "4", "false", "-1", "1g"), "1g", INDETERMINATE, tasks_succeeded=12, executors_lost=1
            ),
            Escalate(),
            id="lost-an-executor-at-the-budget",
        ),
    ],
)
def test_each_rule_answers_the_evidence_it_reads(monkeypatch, index, message, action):
    """Rule ``index`` gives its action, and without it the runbook answers otherwise. A driver that took 5 of 96
    tasks' results, 75.6 MiB, would need 1,451.52 MiB for all of them, over the largest limit, 1g; 5 of 16 tasks'
    77.9 MiB project to 249.28 MiB."""
    assert runbook_action(message, ACTION_SPACE) == action
    monkeypatch.setattr(runbook, "RULES", runbook.RULES[:index] + runbook.RULES[index + 1 :])
    assert runbook_action(message, ACTION_SPACE) != action


@pytest.mark.parametrize(
    ("index", "message", "first", "second"),
    [
        pytest.param(
            0,
            _message(
                _config("512m", "4", "false", "10m", "1g"),
                "2g",
                _over_limit(4, 1100.0, "1024.0 MiB"),
                join_strategy="BroadcastHashJoin",
            ),
            Reconfigure(_config("2g", "32", "false", "-1", "1g")),
            Escalate(),
            id="broadcast-before-the-largest-limit",
        ),
        pytest.param(
            1,
            _message(
                _config("512m", "4", "false", "-1", "64m"),
                "1g",
                _over_limit(5, 75.6),
                failed_stage="result stage, 96 tasks",
            ),
            Escalate(),
            Reconfigure(_config("512m", "4", "false", "-1", "1g")),
            id="largest-limit-before-raising-the-limit",
        ),
        pytest.param(
            2,
            _message(
                _config("512m", "4", "true", "-1", "64m"),
                "1g",
                f"{_over_limit(3, 70.0)}; {NO_MEMORY}",
                failed_stage="shuffle map stage, 4 tasks",
                join_strategy="ShuffledHashJoin",
                shuffle_write_uncompressed_bytes=SHUFFLED_BYTES,
            ),
            Reconfigure(_config("512m", "4", "true", "-1", "1g")),
            Reconfigure(_config("1g", "32", "false", "-1", "64m")),
            id="raising-the-limit-before-the-hash-join",
        ),
        pytest.param(
            3,
            _message(
                _config("512m", "4", "true", "-1", "64m"),
                "512m",
                NO_MEMORY,
                join_strategy="ShuffledHashJoin, SortMergeJoin",
                shuffle_write_uncompressed_bytes=SHUFFLED_BYTES,
            ),
            Reconfigure(_config("512m", "200", "false", "-1", "64m")),
            Reconfigure(_config("512m", "32", "true", "-1", "64m")),
            id="hash-join-before-the-sort-merge-join",
        ),
        pytest.param(
            4,
            _message(_config("1g", "4", "false", "-1", "64m"), "1g", FETCH, join_strategy="SortMergeJoin"),
            Reconfigure(_config("1g", "32", "false", "-1", "64m")),
            Escalate(),
            id="sort-merge-join-before-memory-at-the-budget",
        ),
    ],
)
def test_of_two_rules_that_match_the_earlier_answers(monkeypatch, index, message, first, second):
    """Rules ``index`` and ``index + 1`` both match: the first answer is rule ``index``'s, and the later rule's
    answer shows once rule ``index`` is gone."""
    assert runbook_action(message, ACTION_SPACE) == first
    monkeypatch.setattr(runbook, "RULES", runbook.RULES[:index] + runbook.RULES[index + 1 :])
    assert runbook_action(message, ACTION_SPACE) == second


@pytest.mark.parametrize(
    ("status", "summary"),
    [("timeout", None), ("wrong_output", None), ("failed", DISK)],
    ids=["timeout", "wrong", "disk"],
)
def test_evidence_no_rule_knows_gets_the_current_configuration_at_the_budget(status, summary):
    """A run that timed out, gave wrong output or failed on an error no rule reads gets the start configuration with
    the executor memory at the budget, where the same run out of executor memory escalates. A text not laid out as a
    user message raises instead."""
    start = _config("512m", "4", "true", "10m", "64m")
    message = _message(start, "2g", summary, status, tasks_succeeded=0)
    assert runbook_action(message, ACTION_SPACE) == Reconfigure({**start, MEMORY_PARAMETER: "2g"})
    assert runbook_action(_message(start, "2g", HEAP, tasks_succeeded=0), ACTION_SPACE) == Escalate()
    with pytest.raises(ValueError, match="not laid out as a Spark recovery user message"):
        runbook_action(message.replace("Runtime metrics:", "Metrics:"), ACTION_SPACE)
    with pytest.raises(ValueError, match="a metric line is not a name and a value: 'tasks_succeeded 0'"):
        runbook_action(message.replace("tasks_succeeded: 0", "tasks_succeeded 0"), ACTION_SPACE)


def test_every_answer_over_a_tables_items_is_an_action_within_the_budget():
    """Each of the 8 jobs starts 36 items at 512m, 72 at 1g and 108 at 2g. Every answer parses as an escalation or a
    configuration within its item's budget; some escalate and some change more than the executor memory."""
    items = build_items(TABLE)
    assert len(items) == 8 * (36 + 72 + 108)
    answers = [baselines.runbook_answer(TABLE, item, shown_run(TABLE, item, 0)) for item in items]
    actions = [ACTION_SPACE.parse_answer(answer) for answer in answers]
    for item, action in zip(items, actions, strict=True):
        assert action == Escalate() or (
            isinstance(action, Reconfigure) and ACTION_SPACE.is_within_budget(action.configuration, item.budget)
        ), (item, action)
    changed = [
        isinstance(action, Reconfigure) and action != Reconfigure({**item.start_config, MEMORY_PARAMETER: item.budget})
        for item, action in zip(items, actions, strict=True)
    ]
    assert Escalate() in actions
    assert any(changed)


def test_the_policy_hands_the_runbook_the_user_message_and_the_action_space_alone(monkeypatch):
    """The policy calls the runbook once, with the user message a model reads for the item and its shown run and with
    the table's action space, and answers with the runbook's action: escalation, for an aggregation whose executors
    ran out of memory before a task finished."""
    calls = []

    def recorded(*args, **kwargs):
        calls.append((args, kwargs))
        return runbook_action(*args, **kwargs)

    monkeypatch.setattr(baselines, "runbook_action", recorded)
    item = Item("skew-1", _config("512m", "4", "false", "-1", "64m"), "2g")
    shown = shown_run(TABLE, item, 0)
    assert baselines.runbook_answer(TABLE, item, shown) == ACTION_SPACE.format_action(Escalate())
    assert calls == [((build_messages(TABLE, item, shown)[1]["content"], TABLE.space), {})]
    assert calls[0][0][1] is TABLE.space


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
