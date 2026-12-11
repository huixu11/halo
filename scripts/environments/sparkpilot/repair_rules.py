"""SparkPilot's rule baseline: a policy with no model that repairs a failed Spark job's config by fixed if-then rules,
within the executor-memory budget get_summary states. It reads only the tool results a model reads, and derives each
assistant turn from a chat-completions request's messages alone."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from string import Formatter
from typing import Any, NamedTuple

from halo.environments.episodes.messages import TRUNCATION_MARKER
from halo.environments.tasks.sparkpilot_service.client import CONFIG_OPTIONS, MEMORY_KEY, memory_rank
from halo.environments.tools.definitions import TOOL_ERROR_PREFIX

# A config line of get_summary's result, "  <key> = <value>", which a note on a pending change may follow.
_CONFIG_LINE = re.compile(r"^  (spark\.\S+) = (\S+)", re.MULTILINE)
# The line of get_summary's result that states the start's executor-memory budget, when it has one.
_BUDGET_LINE = re.compile(rf"^Memory budget: {re.escape(MEMORY_KEY)} at most (\S+)\.", re.MULTILINE)
# The rules' answer once the last rerun failed and they have no change left to try.
NOT_FIXED = "The job is not fixed: the last rerun still fails and the rules have no change left to try."
# The end of a tool result the environment cut to its max_observation_chars: TRUNCATION_MARKER, any count filled in.
_CUT_RESULT = re.compile(
    "".join(
        re.escape(text) + (r"\d+" if field is not None else "")
        for text, field, _, _ in Formatter().parse(TRUNCATION_MARKER)
    )
    + r"\Z"
)


@dataclass(frozen=True)
class ConfigRepair:
    """A config change and the cause it answers, which the final answer names."""

    key: str
    value: str
    cause: str


@dataclass(frozen=True)
class RepairRule:
    """``repair``, taken when ``signal`` occurs in the line of a run's report that opens with ``line``."""

    line: str
    signal: str
    repair: ConfigRepair


class _PolicyCall(NamedTuple):
    """One tool call of the policy as a request's messages hold it, with the text of its result."""

    name: str
    arguments: dict[str, Any]
    result: str


def _build_largest_repair(key: str, cause: str) -> ConfigRepair:
    """The repair setting ``key`` to the largest of its choices, which the Spark service lists smallest first;
    ``find_repair`` lowers an executor memory to the start's budget."""
    _, _, choices = CONFIG_OPTIONS[key]
    return ConfigRepair(key, choices[-1], cause)


# In the order the rules are tried.
REPAIR_RULES = (
    RepairRule(
        "Error:",
        "Not enough memory to build and broadcast",
        ConfigRepair(
            "spark.sql.autoBroadcastJoinThreshold", "-1", "the broadcast table did not fit in the driver's memory"
        ),
    ),
    RepairRule(
        "Error:",
        "is bigger than spark.driver.maxResultSize",
        _build_largest_repair(
            "spark.driver.maxResultSize", "the results sent to the driver exceeded spark.driver.maxResultSize"
        ),
    ),
    RepairRule(
        "Executor log:",
        "OutOfMemoryError",
        _build_largest_repair("spark.executor.memory", "an executor ran out of heap memory"),
    ),
)
# Taken when no rule has a change to make for the last failure, the episode's one unchanged rerun is spent and the
# config does not hold it yet.
LAST_RESORT = ConfigRepair(
    "spark.sql.autoBroadcastJoinThreshold",
    "-1",
    "the failure before this change left no rule a change to make and the episode's one unchanged rerun was spent, "
    "so broadcast joins were turned off",
)


def _report_line(report: str, opening: str) -> str:
    """The first line of ``report`` that opens with ``opening`` once stripped, stripped; "" when none does."""
    return next((line for line in map(str.strip, report.splitlines()) if line.startswith(opening)), "")


def find_memory_budget(summary: str) -> str | None:
    """The executor-memory budget get_summary's result states, None when the start has none."""
    match = _BUDGET_LINE.search(summary)
    return match.group(1) if match else None


def _within_budget(repair: ConfigRepair, memory_budget: str | None) -> ConfigRepair:
    """``repair`` with an executor memory above ``memory_budget`` lowered to it, the largest value set_config then
    takes."""
    if memory_budget is None or repair.key != MEMORY_KEY or memory_rank(repair.value) <= memory_rank(memory_budget):
        return repair
    return replace(repair, value=memory_budget)


def find_repair(report: str, config: Mapping[str, str], memory_budget: str | None = None) -> ConfigRepair | None:
    """The repair of the first rule, in table order, whose signal occurs in the line of ``report`` that opens with the
    rule's line and whose value, an executor memory lowered to ``memory_budget``, ``config`` does not hold yet, or
    None."""
    for rule in REPAIR_RULES:
        repair = _within_budget(rule.repair, memory_budget)
        if rule.signal in _report_line(report, rule.line) and config[repair.key] != repair.value:
            return repair
    return None


def _policy_calls(messages: list[dict[str, Any]]) -> list[_PolicyCall]:
    """The tool calls of the assistant turns in ``messages``, in order, each with the result of the tool message that
    carries its id."""
    results = {message["tool_call_id"]: message["content"] for message in messages if message["role"] == "tool"}
    return [
        _PolicyCall(call["function"]["name"], json.loads(call["function"]["arguments"]), results[call["id"]])
        for message in messages
        if message["role"] == "assistant"
        for call in message.get("tool_calls") or ()
    ]


def _current_config(calls: list[_PolicyCall]) -> dict[str, str]:
    """The config the first call, get_summary, listed, with the policy's set_config calls laid over it. Raises
    RuntimeError when that list holds no value for a key the rules read: get_summary no longer prints that key's
    ``  <key> = <value>`` line."""
    listed = dict(_CONFIG_LINE.findall(calls[0].result))
    if missing := sorted(({rule.repair.key for rule in REPAIR_RULES} | {LAST_RESORT.key}) - listed.keys()):
        raise RuntimeError(
            f"get_summary's result lists no value for {', '.join(missing)}, which the repair rules read: it no longer "
            f"prints a '  <key> = <value>' line for each; update _CONFIG_LINE to the lines it prints"
        )
    return listed | {call.arguments["key"]: call.arguments["value"] for call in calls if call.name == "set_config"}


def _plain_reruns(calls: list[_PolicyCall]) -> int:
    """The policy's reruns that follow no set_config call, each a rerun of the config the run before it ran."""
    return sum(call.name == "rerun" and before.name != "set_config" for before, call in pairwise(calls))


def _next_repair(calls: list[_PolicyCall]) -> ConfigRepair | None:
    """The repair after ``calls``, whose last reported a run that did not succeed: the one find_repair takes from that
    report, else the last resort once the episode's one unchanged rerun is spent and while the config does not hold
    it, else None."""
    config = _current_config(calls)
    if (repair := find_repair(calls[-1].result, config, find_memory_budget(calls[0].result))) is not None:
        return repair
    if _plain_reruns(calls) and config[LAST_RESORT.key] != LAST_RESORT.value:
        return LAST_RESORT
    return None


def _fixed_answer(calls: list[_PolicyCall]) -> str:
    """The answer after ``calls``, whose last rerun succeeded: each config change with its cause, which replaying the
    rules on the calls before the change finds again."""
    repairs = [_next_repair(calls[:index]) for index, call in enumerate(calls) if call.name == "set_config"]
    if not repairs:
        return (
            "No rule had a change to make for the first run's report, and a rerun with no change succeeded, which "
            "points to a transient fault."
        )
    changes = "; ".join(f"{repair.key} = {repair.value}, because {repair.cause}" for repair in repairs)
    return f"The last rerun succeeded after these config changes: {changes}."


def _build_tool_call(index: int, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """The policy's ``index``-th tool call of its episode, as a served model's reply carries one."""
    return {
        "id": f"call-{index}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments or {})},
    }


def resolve_repair_turn(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """The rules' next assistant turn after a chat-completions request's ``messages``: its text and its tool calls, one
    call, or none on the final answer, which follows any call that came back as a tool error. Under a memory budget
    the rules escalate where they would answer that the job is not fixed. Raises RuntimeError when a tool result the
    messages hold was cut to the environment's max_observation_chars, or when get_summary's result lists no value for
    a key the rules read."""
    calls = _policy_calls(messages)
    if (cut := next((call for call in calls if _CUT_RESULT.search(call.result)), None)) is not None:
        raise RuntimeError(
            f"the {cut.name} call's result was cut to the environment's max_observation_chars, so it may lack a line "
            f"the repair rules read; raise max_observation_chars in the environment's options above the longest "
            f"result its tools return"
        )
    if not calls:
        return "", [_build_tool_call(0, "get_summary")]
    last = calls[-1]
    if last.result.startswith(TOOL_ERROR_PREFIX):
        return f'No rerun has succeeded: the {last.name} call returned "{last.result}".', []
    if last.name == "set_config":
        return "", [_build_tool_call(len(calls), "rerun")]
    if last.name == "rerun" and _report_line(last.result, "SUCCEEDED"):
        return _fixed_answer(calls), []
    if (repair := _next_repair(calls)) is not None:
        return "", [_build_tool_call(len(calls), "set_config", {"key": repair.key, "value": repair.value})]
    if not _plain_reruns(calls):
        return "", [_build_tool_call(len(calls), "rerun")]
    if (budget := find_memory_budget(calls[0].result)) is not None:
        reason = f"Within the memory budget of {budget}: {NOT_FIXED}"
        return "", [_build_tool_call(len(calls), "escalate", {"reason": reason})]
    return NOT_FIXED, []
