"""SFT rows from the repair rules' SparkPilot episodes on the replay backend, kept within each start's memory budget:
each trainable assistant turn of an episode graded at least ``--min_score``, distinct within its row, in the format of
``offline.py --sft-out``, one file per job, from the rows that start from a failure.

    python scripts/environments/sparkpilot/rule_demonstrations.py --out_dir <new dir> [--limit <n>] [--min_score <s>]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from halo.environments.tasks.sparkpilot import SparkPilotEnvironment
from halo.environments.tasks.sparkpilot_service.client import (
    CONFIG_OPTIONS,
    MEMORY_KEY,
    TRAIN_PATH,
    build_environment,
    memory_rank,
)
from halo.environments.tasks.sparkpilot_service.offline import Policy, Turn, collect_task, sft_rows
from halo.environments.tools.definitions import TOOL_ERROR_PREFIX
from scripts.environments.sparkpilot.repair_rules import (
    LAST_RESORT,
    REPAIR_RULES,
    find_memory_budget,
    find_repair,
    resolve_repair_turn,
)

SUMMARY_FILE = "summary.json"
PARTITIONS_KEY = "spark.sql.shuffle.partitions"
CORES_KEY = "spark.executor.cores"
BROADCAST_KEY = "spark.sql.autoBroadcastJoinThreshold"
BROADCAST_OFF = CONFIG_OPTIONS[BROADCAST_KEY][2][0]
BROADCAST_PLAN = "BroadcastExchange"
BROADCAST_CAUSE = (
    f"show_plan shows a {BROADCAST_PLAN}, and every executor holds the whole broadcast table in a heap the memory "
    "budget caps"
)
CONFIG_LINE = re.compile(r"^  (spark\.\S+) = (\S+)", re.MULTILINE)
REWRITE_LINE = re.compile(r"^  (\w+): (.*)$", re.MULTILINE)
REWRITES_HEADER = "Rewrites (apply_rewrite):"
SAME_RESULT = "Same result."
MEMORY_REPAIR = next(rule.repair for rule in REPAIR_RULES if rule.repair.key == MEMORY_KEY)
FALLBACKS = (
    (
        PARTITIONS_KEY,
        CONFIG_OPTIONS[PARTITIONS_KEY][2][-1],
        "more shuffle partitions leave each task a smaller share of the data to hold in memory",
    ),
    (CORES_KEY, CONFIG_OPTIONS[CORES_KEY][2][0], "fewer cores per executor leave each running task more of its heap"),
)


class PolicyCall(NamedTuple):
    """One tool call of the policy, with its parsed arguments and its result's text."""

    name: str
    arguments: dict[str, Any]
    result: str

    @property
    def took(self) -> bool:
        return not self.result.startswith(TOOL_ERROR_PREFIX)


def resolve_policy_calls(messages: Sequence[Mapping[str, Any]]) -> list[PolicyCall]:
    """The tool calls of the assistant turns in ``messages``, in order, each with its tool message's result. Raises
    KeyError on a call no tool message answers."""
    results = {message["tool_call_id"]: str(message["content"]) for message in messages if message["role"] == "tool"}
    return [
        PolicyCall(call["function"]["name"], json.loads(call["function"]["arguments"] or "{}"), results[call["id"]])
        for message in messages
        if message["role"] == "assistant"
        for call in message.get("tool_calls") or ()
    ]


def _summary(calls: Sequence[PolicyCall]) -> str:
    return next((call.result for call in calls if call.name == "get_summary"), "")


def resolve_config(calls: Sequence[PolicyCall]) -> dict[str, str]:
    """The config get_summary listed with each set_config call that took laid over it, every value as text."""
    taken = {
        call.arguments["key"]: str(call.arguments["value"])
        for call in calls
        if call.name == "set_config" and call.took
    }
    return dict(CONFIG_LINE.findall(_summary(calls))) | taken


def resolve_same_result_rewrites(calls: Sequence[PolicyCall]) -> dict[str, str]:
    """The rewrites get_summary lists as giving the same result, the original code aside, each with its description:
    empty before get_summary ran."""
    _, _, block = _summary(calls).partition(REWRITES_HEADER)
    return {name: text for name, text in REWRITE_LINE.findall(block) if name != "none" and SAME_RESULT in text}


def _succeeded(result: str) -> bool:
    return any(line.strip().startswith("SUCCEEDED") for line in result.splitlines())


def _tool_call(index: int, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": f"call-{index}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(dict(arguments))},
    }


def _has_own_change(calls: Sequence[PolicyCall]) -> bool:
    """Whether ``calls`` hold a step the rules never take: a show_plan call, which only the budget fallbacks make, a
    rewrite, a FALLBACKS change, or the executor memory set below the value the rules raise it to."""
    fallback_keys = {key for key, _, _ in FALLBACKS}
    return any(
        call.name in ("show_plan", "apply_rewrite")
        or (call.name == "set_config" and call.arguments["key"] in fallback_keys)
        or (
            call.name == "set_config"
            and call.arguments["key"] == MEMORY_KEY
            and call.arguments["value"] != MEMORY_REPAIR.value
        )
        for call in calls
    )


def _change_cause(calls: Sequence[PolicyCall], index: int, budget: str) -> str:
    """Why the set_config call at ``index`` was made: a fallback's cause, the broadcast join show_plan just showed, the
    memory rule's, or the cause of the rule the report before it triggered, which replaying ``find_repair`` on that
    report finds again."""
    key, value = calls[index].arguments["key"], str(calls[index].arguments["value"])
    if cause := next((cause for fallback_key, _, cause in FALLBACKS if fallback_key == key), None):
        return cause
    if key == BROADCAST_KEY and calls[index - 1].name == "show_plan":
        return BROADCAST_CAUSE
    if key == MEMORY_KEY:
        limit = f", the most the memory budget of {budget} allows" if value == budget else ""
        return f"{MEMORY_REPAIR.cause}{limit}"
    repair = find_repair(calls[index - 1].result, resolve_config(calls[:index]))
    if repair is not None and (repair.key, repair.value) == (key, value):
        return repair.cause
    if (LAST_RESORT.key, LAST_RESORT.value) == (key, value):
        return LAST_RESORT.cause
    raise RuntimeError(f"set_config {key} = {value} matches no repair rule, fallback or the last resort")


def _fixed_answer(calls: Sequence[PolicyCall], budget: str) -> str:
    changes = [
        f"{call.arguments['key']} = {call.arguments['value']}, because {_change_cause(calls, index, budget)}"
        for index, call in enumerate(calls)
        if call.name == "set_config" and call.took
    ]
    rewrites = [call.arguments["rewrite"] for call in calls if call.name == "apply_rewrite" and call.took]
    if rewrites:
        described = resolve_same_result_rewrites(calls)[rewrites[-1]]
        changes.append(f"the {rewrites[-1]} rewrite, which get_summary describes as: {described}")
    return f"The last rerun succeeded within the memory budget of {budget} after these changes: {'; '.join(changes)}."


def _escalation_reason(config: Mapping[str, str], budget: str, rewrites: Sequence[str]) -> str:
    settings = ", ".join(f"{key} = {config[key]}" for key, _, _ in FALLBACKS)
    after = (
        f", after every rewrite get_summary lists as keeping the result ({', '.join(rewrites)})" if rewrites else ""
    )
    return (
        f"The executors still run out of heap at {MEMORY_KEY} = {budget}, the most the budget allows, with "
        f"{settings}{after}."
    )


def _budget_fallback(calls: Sequence[PolicyCall], budget: str) -> dict[str, Any]:
    """The next step once the rules would raise the executor memory past ``budget``: the memory at the budget, then,
    while broadcast joins are on, show_plan and broadcast joins off when it shows one, then each FALLBACKS change the
    config lacks, then each same-result rewrite get_summary lists, then escalate."""
    index = len(calls)
    config = resolve_config(calls)
    if memory_rank(config[MEMORY_KEY]) < memory_rank(budget):
        return _tool_call(index, "set_config", {"key": MEMORY_KEY, "value": budget})
    if config[BROADCAST_KEY] != BROADCAST_OFF:
        plan = next((call.result for call in reversed(calls) if call.name == "show_plan" and call.took), None)
        if plan is None:
            return _tool_call(index, "show_plan", {})
        if BROADCAST_PLAN in plan:
            return _tool_call(index, "set_config", {"key": BROADCAST_KEY, "value": BROADCAST_OFF})
    for key, value, _ in FALLBACKS:
        if config[key] != str(value):
            return _tool_call(index, "set_config", {"key": key, "value": value})
    applied = [call.arguments["rewrite"] for call in calls if call.name == "apply_rewrite" and call.took]
    if rewrite := next((name for name in resolve_same_result_rewrites(calls) if name not in applied), None):
        return _tool_call(index, "apply_rewrite", {"rewrite": rewrite})
    return _tool_call(index, "escalate", {"reason": _escalation_reason(config, budget, applied)})


def _rules_raise_memory_past(calls: Sequence[PolicyCall], budget: str) -> bool:
    """Whether the repair rules, read with no budget, would raise the executor memory past ``budget`` after ``calls``:
    the memory rule fires on the last result, which reported a run that did not succeed."""
    last = calls[-1]
    if not last.took or last.name == "set_config" or (last.name == "rerun" and _succeeded(last.result)):
        return False
    repair = find_repair(last.result, resolve_config(calls))
    return repair is not None and repair.key == MEMORY_KEY and memory_rank(repair.value) > memory_rank(budget)


def resolve_budget_turn(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """The repair rules' next turn kept within the start's memory budget: where the rules, read with no budget, would
    raise the executor memory past it, the next ``_budget_fallback`` step instead. Every change is rerun; an answer
    that the job is not fixed escalates instead, and a fixed episode with a step of its own answers with each change's
    cause. Without a budget the rules' own turn stands."""
    calls = resolve_policy_calls(messages)
    budget = find_memory_budget(_summary(calls))
    if budget is None:
        return resolve_repair_turn(messages)
    index = len(calls)
    if calls[-1].name == "apply_rewrite" and calls[-1].took:
        return "", [_tool_call(index, "rerun", {})]
    if calls[-1].name == "show_plan" and calls[-1].took:
        return "", [_budget_fallback(calls, budget)]
    if calls[-1].name == "rerun" and _succeeded(calls[-1].result) and _has_own_change(calls):
        return _fixed_answer(calls, budget), []
    text, proposed = resolve_repair_turn(messages)
    if _rules_raise_memory_past(calls, budget):
        return "", [_budget_fallback(calls, budget)]
    if proposed:
        return text, proposed
    reruns = [call for call in calls if call.name == "rerun" and call.took]
    if not reruns or not _succeeded(reruns[-1].result):
        return "", [_tool_call(index, "escalate", {"reason": f"Within the memory budget of {budget}: {text}"})]
    return text, proposed


def build_rules_policy() -> Policy:
    """The budget-kept repair rules as a collector policy: each of the ``n`` turns asked for is their one next turn."""

    async def sample(messages: list[dict[str, Any]], tools: list[dict[str, Any]], n: int) -> list[Turn]:
        text, calls = resolve_budget_turn(messages)
        return [Turn(content=text, tool_calls=tuple(calls), finish_reason="tool_calls" if calls else "stop")] * n

    return sample


async def play_episodes(
    env: SparkPilotEnvironment, rows: Sequence[Mapping[str, Any]], policy: Policy, concurrency: int = 16
) -> list[list[tuple[float, list[list[dict[str, Any]]]]]]:
    """Each row's episodes under ``policy``, in row order, as the collector records them: the grade and one message
    list per trainable assistant turn. A row whose episode the environment graded invalid has none."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(row: Mapping[str, Any]) -> list[tuple[float, list[list[dict[str, Any]]]]]:
        episodes: list[tuple[float, list[list[dict[str, Any]]]]] = []
        async with semaphore:
            await collect_task(env, dict(row), policy, group_size=1, branch_turns=1, episodes=episodes)
        return episodes

    return list(await asyncio.gather(*(one(row) for row in rows)))


def rows_by_job(rows: Sequence[Mapping[str, Any]], limit: int | None = None) -> dict[str, list[Mapping[str, Any]]]:
    """The rows of each job in file order, the first ``limit`` of each when given."""
    by_job: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_job.setdefault(row["job"], []).append(row)
    return {job: job_rows[:limit] for job, job_rows in by_job.items()}


def _last_call_name(row: Mapping[str, Any]) -> str | None:
    calls = row["messages"][-1].get("tool_calls")
    return calls[0]["function"]["name"] if calls else None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out_dir", required=True, help="A new directory for <job>.sft.jsonl and summary.json.")
    parser.add_argument("--dataset", default=TRAIN_PATH, help="SparkPilot rows to play (default: the training rows).")
    parser.add_argument("--limit", type=int, help="Play only the first this many rows of each job.")
    parser.add_argument("--min_score", type=float, default=0.5, help="Lowest episode grade whose turns are kept.")
    args = parser.parse_args(argv)
    with open(args.dataset) as f:
        # A slow start already runs correctly, so the rules have nothing to repair.
        rows = [row for line in f if line.strip() and (row := json.loads(line))["task"] == "failure"]
    os.makedirs(args.out_dir)
    env = build_environment()
    policy = build_rules_policy()
    tools = env.get_tools_schema()
    summary: dict[str, Any] = {"dataset": args.dataset, "min_score": args.min_score, "jobs": {}}
    try:
        for job, job_rows in rows_by_job(rows, args.limit).items():
            per_row = asyncio.run(play_episodes(env, job_rows, policy))
            sft = [row for episodes in per_row for row in sft_rows(episodes, tools, min_score=args.min_score)]
            with open(os.path.join(args.out_dir, f"{job}.sft.jsonl"), "w") as f:
                for row in sft:
                    f.write(json.dumps(row) + "\n")
            grades = [grade for episodes in per_row for grade, _ in episodes]
            summary["jobs"][job] = {
                "rows": len(job_rows),
                "episodes": len(grades),
                "episodes_kept": sum(grade >= args.min_score for grade in grades),
                "mean_grade": round(statistics.fmean(grades), 4) if grades else None,
                "sft_rows": len(sft),
                "escalate_rows": sum(_last_call_name(row) == "escalate" for row in sft),
            }
    finally:
        env.close()
    with open(os.path.join(args.out_dir, SUMMARY_FILE), "w") as f:
        f.write(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
