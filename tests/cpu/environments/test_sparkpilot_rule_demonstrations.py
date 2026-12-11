#!/usr/bin/env python
"""SFT rows from the repair rules' SparkPilot episodes kept within each start's memory budget, on the packaged replay
table: an unfixable start escalates after every fallback, a broadcast plan turns broadcast joins off first, a fixed
start answers with each change and its own cause, the rules' answer stands where they acted alone, every kept call fits
the tool schema, a grade floor above every episode keeps none, and a row renders with the Nemotron template."""

import asyncio
import json

import pytest

from halo.data.chat_render import render_chat_template
from halo.environments.tasks.sparkpilot_service.client import (
    MEMORY_KEY,
    TRAIN_PATH,
    build_environment,
    parse_job_id,
)
from halo.environments.tasks.sparkpilot_service.grid import REWRITES
from halo.environments.tools.definitions import TOOL_ERROR_PREFIX
from scripts.environments.sparkpilot import rule_demonstrations
from scripts.environments.sparkpilot.repair_rules import (
    LAST_RESORT,
    REPAIR_RULES,
    find_memory_budget,
    resolve_repair_turn,
)
from tests.common.models import NEMOTRON_3_5_LIGHTNING
from tests.common.tokenizers import load_cached_tokenizer

ROWS_PER_JOB = 3


@pytest.fixture(scope="module")
def env():
    env = build_environment()
    yield env
    env.close()


@pytest.fixture(scope="module")
def training_rows():
    """The training rows that start from a failure, the only ones the rules repair."""
    with open(TRAIN_PATH) as f:
        return [row for line in f if line.strip() and (row := json.loads(line))["task"] == "failure"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("demonstrations") / "out"
    rule_demonstrations.main(["--out_dir", str(out_dir), "--limit", str(ROWS_PER_JOB)])
    return out_dir


def _start_config(env, row):
    record_id, _ = parse_job_id(row["spark_job_id"])
    return env.client.table.by_record[record_id]["config"]


def _episodes(env, rows):
    """(row, grade, messages) of each row's one episode under the rules policy."""
    per_row = asyncio.run(rule_demonstrations.play_episodes(env, rows, rule_demonstrations.build_rules_policy()))
    return [(row, grade, turn_rows[-1]) for row, ((grade, turn_rows),) in zip(rows, per_row, strict=True)]


def _calls(messages):
    return rule_demonstrations.resolve_policy_calls(messages[:-1]) + [
        rule_demonstrations.PolicyCall(call["function"]["name"], json.loads(call["function"]["arguments"]), "")
        for call in messages[-1].get("tool_calls") or ()
    ]


def test_an_unfixable_budget_escalates_after_every_fallback(env, training_rows):
    row = next(
        row
        for row in training_rows
        if row["job"] == "agg_skew"
        and row["memory_budget"] == "512m"
        and row["fault"] == "none"
        and _start_config(env, row)["spark.sql.shuffle.partitions"] != "200"
        and _start_config(env, row)["spark.executor.cores"] != "1"
        and _start_config(env, row)[rule_demonstrations.BROADCAST_KEY] != "-1"
    )
    ((_, grade, messages),) = _episodes(env, [row])
    calls = _calls(messages)
    assert grade >= 0.5
    assert [call.name for call in calls] == [
        "get_summary",
        "show_plan",
        "set_config",
        "rerun",
        "set_config",
        "rerun",
        "apply_rewrite",
        "rerun",
        "escalate",
    ]
    assert rule_demonstrations.BROADCAST_PLAN not in calls[1].result
    assert [(call.arguments["key"], call.arguments["value"]) for call in calls if call.name == "set_config"] == [
        ("spark.sql.shuffle.partitions", 200),
        ("spark.executor.cores", 1),
    ]
    assert calls[6].arguments == {"rewrite": "salt_keys"}
    assert calls[-1].arguments["reason"] == (
        "The executors still run out of heap at spark.executor.memory = 512m, the most the budget allows, with "
        "spark.sql.shuffle.partitions = 200, spark.executor.cores = 1, after every rewrite get_summary lists as "
        "keeping the result (salt_keys)."
    )


def test_a_broadcast_plan_turns_broadcast_joins_off_before_any_fallback(env, training_rows):
    rows = [row for row in training_rows if row["job"] == "broadcast_join" and row["memory_budget"] == "512m"]
    fallback_keys = {key for key, _, _ in rule_demonstrations.FALLBACKS}
    planned = 0
    for _, grade, messages in _episodes(env, rows):
        calls = _calls(messages)
        names = [call.name for call in calls]
        if "show_plan" not in names:
            continue
        planned += 1
        plan = calls[names.index("show_plan")]
        after = calls[names.index("show_plan") + 1]
        assert rule_demonstrations.BROADCAST_PLAN in plan.result
        assert (after.name, after.arguments) == (
            "set_config",
            {"key": rule_demonstrations.BROADCAST_KEY, "value": rule_demonstrations.BROADCAST_OFF},
        )
        assert not any(call.name == "set_config" and call.arguments["key"] in fallback_keys for call in calls)
        assert grade >= 0.5
        assert f"= -1, because {rule_demonstrations.BROADCAST_CAUSE}" in messages[-1]["content"]
    assert planned


def test_a_fixed_budget_answers_with_each_change_and_its_cause(env, training_rows):
    rows = [
        row
        for row in training_rows
        if row["job"] == "agg_skew"
        and row["memory_budget"] == "1g"
        and row["fault"] == "none"
        and _start_config(env, row)[MEMORY_KEY] == "512m"
    ]
    memory_cause = next(rule.repair.cause for rule in REPAIR_RULES if rule.repair.key == MEMORY_KEY)
    for _, grade, messages in _episodes(env, rows):
        calls = _calls(messages)
        assert grade >= 0.5 and "escalate" not in [call.name for call in calls]
        answer = messages[-1]["content"]
        assert answer.startswith("The last rerun succeeded within the memory budget of 1g after these changes: ")
        assert f"{MEMORY_KEY} = 1g, because {memory_cause}, the most the memory budget of 1g allows" in answer
        for call in calls:
            if call.name == "set_config":
                assert f"{call.arguments['key']} = {call.arguments['value']}, because " in answer
            if call.name == "apply_rewrite":
                assert REWRITES["agg_skew"][call.arguments["rewrite"]] in answer


def _conversation(steps):
    messages = [{"role": "user", "content": "The Spark job `agg_skew` failed."}]
    for index, (name, arguments, result) in enumerate(steps):
        call = {
            "id": f"call-{index}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": result})
    return messages


def _next_call(steps):
    text, calls = rule_demonstrations.resolve_budget_turn(_conversation(steps))
    return text, [(call["function"]["name"], json.loads(call["function"]["arguments"])) for call in calls]


def _start_summary_and_plan(env, row):
    session = f"start-{row['spark_job_id']}"
    summary = asyncio.run(env.client.get_summary(job_id=row["spark_job_id"], session_id=session))
    plan = asyncio.run(env.client.show_plan(job_id=row["spark_job_id"], session_id=session))
    return summary, plan


def test_the_fallback_chain_reruns_each_change_and_describes_a_fixing_rewrite(env, training_rows):
    row = next(
        row
        for row in training_rows
        if row["job"] == "agg_skew"
        and row["memory_budget"] == "1g"
        and row["fault"] == "none"
        and _start_config(env, row)[MEMORY_KEY] == "512m"
        and _start_config(env, row)[rule_demonstrations.BROADCAST_KEY] != "-1"
    )
    summary, plan = _start_summary_and_plan(env, row)
    oom = "Rerun #1:\n  FAILED after 100.0s\n  Executor log: java.lang.OutOfMemoryError: Java heap space"
    steps = [("get_summary", {}, summary)]
    expected = [
        ("set_config", {"key": MEMORY_KEY, "value": "1g"}),
        ("show_plan", {}),
        ("set_config", {"key": "spark.sql.shuffle.partitions", "value": 200}),
        ("set_config", {"key": "spark.executor.cores", "value": 1}),
        ("apply_rewrite", {"rewrite": "salt_keys"}),
    ]
    for name, arguments in expected:
        assert _next_call(steps) == ("", [(name, arguments)])
        if name == "show_plan":
            steps.append((name, arguments, plan))
            continue
        steps.append((name, arguments, "Done."))
        assert _next_call(steps) == ("", [("rerun", {})])
        steps.append(("rerun", {}, oom))
    assert _next_call(steps)[1][0][0] == "escalate"
    after_plain_rerun = [steps[0], ("rerun", {}, oom), ("apply_rewrite", {"rewrite": "salt_keys"}, "Done.")]
    assert _next_call(after_plain_rerun) == ("", [("rerun", {})])
    steps[-1] = ("rerun", {}, "Rerun #4:\n  SUCCEEDED in 9.1s, 10001 output rows, checksum 1")
    answer, calls = _next_call(steps)
    assert calls == []
    assert answer.startswith("The last rerun succeeded within the memory budget of 1g after these changes: ")
    for key, value, cause in rule_demonstrations.FALLBACKS:
        assert f"{key} = {value}, because {cause}" in answer
    assert f"the salt_keys rewrite, which get_summary describes as: {REWRITES['agg_skew']['salt_keys']}" in answer


def test_the_last_resort_keeps_its_own_cause(env, training_rows):
    row = next(
        row
        for row in training_rows
        if row["job"] == "broadcast_join"
        and row["memory_budget"] == "1g"
        and _start_config(env, row)[MEMORY_KEY] == "512m"
        and _start_config(env, row)[LAST_RESORT.key] != LAST_RESORT.value
    )
    summary, _ = _start_summary_and_plan(env, row)
    unmatched = "Rerun #{}:\n  FAILED after 3.0s\n  Error: Py4JJavaError: the worker exited."
    steps = [
        ("get_summary", {}, summary),
        ("set_config", {"key": MEMORY_KEY, "value": "1g"}, "Done."),
        ("rerun", {}, unmatched.format(1)),
        ("rerun", {}, unmatched.format(2)),
    ]
    assert _next_call(steps) == ("", [("set_config", {"key": LAST_RESORT.key, "value": LAST_RESORT.value})])
    steps += [
        ("set_config", {"key": LAST_RESORT.key, "value": LAST_RESORT.value}, "Done."),
        ("rerun", {}, "Rerun #3:\n  SUCCEEDED in 9.1s, 10001 output rows, checksum 1"),
    ]
    answer, calls = _next_call(steps)
    assert calls == []
    assert answer.startswith("The last rerun succeeded within the memory budget of 1g after these changes: ")
    assert f"{LAST_RESORT.key} = {LAST_RESORT.value}, because {LAST_RESORT.cause}" in answer
    assert REPAIR_RULES[0].repair.cause not in answer
    assert rule_demonstrations.BROADCAST_CAUSE not in answer


def test_without_an_own_change_the_rules_answer_stands(env, training_rows):
    rows = [row for row in training_rows if row["memory_budget"] == "2g" and row["job"] == "collect_big"][:5]
    for _, grade, messages in _episodes(env, rows):
        assert grade >= 0.5
        assert messages[-1]["content"] == resolve_repair_turn(messages[:-1])[0]


def test_same_result_rewrites_and_the_budget_come_from_get_summary():
    summary = (
        "Reruns used: 0 of 8.\nMemory budget: spark.executor.memory at most 1g. If no code fixes it, call escalate.\n"
        "Rewrites (apply_rewrite):\n  none: the original code.\n  a: Faster. Same result.\n  b: Covers a sample."
    )
    calls = [rule_demonstrations.PolicyCall("get_summary", {}, summary)]
    assert rule_demonstrations.resolve_same_result_rewrites(calls) == {"a": "Faster. Same result."}
    assert rule_demonstrations.resolve_same_result_rewrites([]) == {}
    assert find_memory_budget(summary) == "1g"
    assert find_memory_budget("") is None


def test_kept_rows_fit_the_tool_schema(run, env):
    summary = json.loads((run / rule_demonstrations.SUMMARY_FILE).read_text())
    schema = {tool["function"]["name"]: tool["function"]["parameters"] for tool in env.get_tools_schema()}
    python_types = {"string": str, "integer": int, "boolean": bool}
    for job, counts in summary["jobs"].items():
        rows = [json.loads(line) for line in (run / f"{job}.sft.jsonl").read_text().splitlines()]
        assert counts["rows"] == counts["episodes"] == ROWS_PER_JOB and counts["sft_rows"] == len(rows)
        openings = [row for row in rows if len(row["messages"]) == 2]
        assert len(openings) == counts["episodes_kept"]
        for row in rows:
            last = row["messages"][-1]
            if not last.get("tool_calls"):
                assert last["content"].strip() and TOOL_ERROR_PREFIX not in last["content"]
            for call in last.get("tool_calls") or ():
                name, arguments = call["function"]["name"], json.loads(call["function"]["arguments"])
                properties = schema[name].get("properties", {})
                assert set(schema[name].get("required", ())) <= set(arguments) <= set(properties)
                for key, value in arguments.items():
                    if "enum" in properties[key]:
                        assert value in properties[key]["enum"]
                    if properties[key].get("type") in python_types:
                        assert isinstance(value, python_types[properties[key]["type"]])


def test_a_grade_floor_above_every_episode_keeps_no_row(tmp_path):
    rule_demonstrations.main(["--out_dir", str(tmp_path / "out"), "--limit", "1", "--min_score", "2"])
    summary = json.loads((tmp_path / "out" / rule_demonstrations.SUMMARY_FILE).read_text())
    for job, counts in summary["jobs"].items():
        assert counts["episodes"] == 1 and counts["episodes_kept"] == counts["sft_rows"] == 0
        assert (tmp_path / "out" / f"{job}.sft.jsonl").read_text() == ""


def test_an_existing_out_dir_is_refused(tmp_path):
    with pytest.raises(FileExistsError):
        rule_demonstrations.main(["--out_dir", str(tmp_path), "--limit", "1"])


def test_an_escalation_renders_with_nemotron_template(env, training_rows):
    tokenizer = load_cached_tokenizer(NEMOTRON_3_5_LIGHTNING)
    row = next(row for row in training_rows if row["job"] == "agg_skew" and row["memory_budget"] == "512m")
    ((_, _, messages),) = _episodes(env, [row])
    text = render_chat_template(tokenizer, messages, tools=env.get_tools_schema())
    history, last_turn = text.rsplit("<|im_start|>assistant", 1)
    assert "<function=get_summary>" in history and "<tool_response>" in history
    assert "<function=escalate>" in last_turn and "<parameter=reason>" in last_turn


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
