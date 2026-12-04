"""The runbook baseline: an on-call engineer's ordered rules for Spark recovery, written and tuned on the train
scenarios of the main split. It reads only the user message a model reads and answers by the first rule that matches,
or with the current configuration at the executor memory budget when none does."""

from __future__ import annotations

import re
import string
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from scripts.environments.spark_recovery.action_space import (
    ADAPTIVE_PARAMETER,
    BROADCAST_PARAMETER,
    MEMORY_PARAMETER,
    PARTITIONS_PARAMETER,
    RESULT_LIMIT_PARAMETER,
    Action,
    ActionSpace,
    Escalate,
    Reconfigure,
    memory_bytes,
)
from scripts.environments.spark_recovery.prompts import METRIC_LINE, NO_METRICS, USER_TEMPLATE

BROADCAST_OFF = "-1"
# The train sort-merge joins ran fastest on 32 partitions: on 4 a partition outgrew 512m, and 200 only added tasks.
JOIN_PARTITIONS = "32"
# Spark keeps this much of every executor heap for itself; execution memory comes out of the rest.
RESERVED_HEAP_BYTES = 300 * 2**20
# An eighth of Spark's 60% unified memory: between the train hash joins whose partitions fit and those that failed.
HASH_PARTITION_FRACTION = 0.075
_DRIVER_LIMIT = "bigger than spark.driver.maxResultSize"
_RESULT_TOTAL = re.compile(r"results of (\d+) tasks \(([\d.]+) MiB\)")
_STAGE_TASKS = re.compile(r"(\d+) tasks")


def _template_pattern(template: str) -> re.Pattern[str]:
    """A pattern matching the text ``template`` formats, each of its fields a named group."""
    parts = [
        re.escape(literal) + (f"(?P<{field}>.*?)" if field is not None else "")
        for literal, field, _, _ in string.Formatter().parse(template)
    ]
    return re.compile("".join(parts), re.DOTALL)


_SECTIONS = _template_pattern(USER_TEMPLATE)
_METRIC = _template_pattern(METRIC_LINE)


@dataclass(frozen=True)
class Evidence:
    """What a user message shows: the job, the configuration that failed, the budget, what went wrong and the runtime
    metrics, each as the message spells it."""

    job: str
    configuration: Mapping[str, str]
    budget: str
    failure: str
    metrics: Mapping[str, str]

    def number(self, name: str) -> float | None:
        """Metric ``name`` as a number, None when the message shows none."""
        return float(self.metrics[name]) if name in self.metrics else None

    def joins(self) -> set[str]:
        """The join operators the run's plan names."""
        return set(self.metrics.get("join_strategy", "").split(", ")) - {""}


def parse_evidence(text: str, space: ActionSpace) -> Evidence:
    """The evidence of user message ``text``; raises unless its sections are laid out as a prompt lays them out and
    its configuration and budget are on ``space``."""
    sections = _SECTIONS.fullmatch(text)
    if sections is None:
        raise ValueError("the text is not laid out as a Spark recovery user message")
    configuration = space.parse_answer(sections["configuration"])
    if not isinstance(configuration, Reconfigure):
        raise ValueError(f"the current configuration does not parse: {configuration}")
    space.validate_budget(sections["budget"])
    lines = [] if sections["metrics"] == NO_METRICS else sections["metrics"].splitlines()
    metrics = [_METRIC.fullmatch(line) for line in lines]
    if None in metrics:
        raise ValueError(f"a metric line is not a name and a value: {lines[metrics.index(None)]!r}")
    values = {metric["name"]: metric["value"] for metric in metrics}
    return Evidence(sections["job"], configuration.configuration, sections["budget"], sections["failure"], values)


def _changed(evidence: Evidence, changes: Mapping[str, str]) -> Reconfigure:
    return Reconfigure({**evidence.configuration, **changes})


def _largest(space: ActionSpace, parameter: str) -> str:
    return max(space.parameters[parameter], key=memory_bytes)


def _executors_exhausted(evidence: Evidence) -> bool:
    """Whether the run's executors ran out of memory or died."""
    named = any(sign in evidence.failure for sign in ("OutOfMemoryError", "ExecutorLostFailure", "FetchFailed"))
    return named or (evidence.number("executors_lost") or 0) > 0


def _broadcast_failed(evidence: Evidence, space: ActionSpace) -> Action | None:
    """A broadcast hash join failed: its broadcast side outgrew the executors or the driver. Turn auto-broadcast off,
    so Spark plans a sort-merge join, on :data:`JOIN_PARTITIONS` partitions with the memory at the budget, and raise
    the driver's limit to the largest when the failure names it."""
    if "BroadcastHashJoin" not in evidence.joins() or evidence.configuration[BROADCAST_PARAMETER] == BROADCAST_OFF:
        return None
    changes = {
        BROADCAST_PARAMETER: BROADCAST_OFF,
        PARTITIONS_PARAMETER: JOIN_PARTITIONS,
        MEMORY_PARAMETER: evidence.budget,
    }
    if _DRIVER_LIMIT in evidence.failure:
        changes[RESULT_LIMIT_PARAMETER] = _largest(space, RESULT_LIMIT_PARAMETER)
    return _changed(evidence, changes)


def _driver_cannot_hold_results(evidence: Evidence, space: ActionSpace) -> Action | None:
    """The results outgrow the largest limit the driver allows: it failed taking them at that limit, or the share it
    took, scaled from the tasks it took to every task of the stage, is over it."""
    if _DRIVER_LIMIT not in evidence.failure and "Exception while getting task result" not in evidence.failure:
        return None
    largest = _largest(space, RESULT_LIMIT_PARAMETER)
    if evidence.configuration[RESULT_LIMIT_PARAMETER] == largest:
        return Escalate()
    total = _RESULT_TOTAL.search(evidence.failure)
    stage = _STAGE_TASKS.search(evidence.metrics.get("failed_stage", ""))
    if total is None or stage is None:
        return None
    projected_bytes = float(total[2]) * 2**20 / int(total[1]) * int(stage[1])
    return Escalate() if projected_bytes > memory_bytes(largest) else None


def _result_limit(evidence: Evidence, space: ActionSpace) -> Action | None:
    """The results outgrew the driver's limit: raise it to the largest. When the plan pairs every row with every row,
    also turn adaptive execution on, which plans the join from the sides' real sizes, at the smallest broadcast
    threshold, so the small side broadcasts."""
    if _DRIVER_LIMIT not in evidence.failure:
        return None
    changes = {RESULT_LIMIT_PARAMETER: _largest(space, RESULT_LIMIT_PARAMETER)}
    if "CartesianProduct" in evidence.joins():
        thresholds = set(space.parameters[BROADCAST_PARAMETER]) - {BROADCAST_OFF}
        changes |= {ADAPTIVE_PARAMETER: "true", BROADCAST_PARAMETER: min(thresholds, key=memory_bytes)}
    return _changed(evidence, changes)


def _hash_join_memory(evidence: Evidence, space: ActionSpace) -> Action | None:
    """A shuffled hash join's task could not get memory for its hash table: turn adaptive execution off, whose
    coalescing merges partitions, and take the fewest partitions whose share of the shuffled bytes fits at the budget,
    the most when the message shows no shuffle size; escalate when even the most do not fit."""
    if "UNABLE_TO_ACQUIRE_MEMORY" not in evidence.failure or "ShuffledHashJoin" not in evidence.joins():
        return None
    room = (memory_bytes(evidence.budget) - RESERVED_HEAP_BYTES) * HASH_PARTITION_FRACTION
    shuffled = evidence.number("shuffle_write_uncompressed_bytes")
    counts = sorted(space.parameters[PARTITIONS_PARAMETER], key=int)
    fitting = counts[-1:] if shuffled is None else [count for count in counts if shuffled / int(count) <= room]
    if not fitting:
        return Escalate()
    return _changed(
        evidence, {ADAPTIVE_PARAMETER: "false", PARTITIONS_PARAMETER: fitting[0], MEMORY_PARAMETER: evidence.budget}
    )


def _sort_merge_partitions(evidence: Evidence, space: ActionSpace) -> Action | None:
    """A sort-merge join's executors ran out of memory or died on fewer than :data:`JOIN_PARTITIONS` partitions: split
    it into that many, with the memory at the budget."""
    died = "SortMergeJoin" in evidence.joins() and _executors_exhausted(evidence)
    if not died or int(evidence.configuration[PARTITIONS_PARAMETER]) >= int(JOIN_PARTITIONS):
        return None
    return _changed(evidence, {PARTITIONS_PARAMETER: JOIN_PARTITIONS, MEMORY_PARAMETER: evidence.budget})


def _memory_cannot_help(evidence: Evidence, space: ActionSpace) -> Action | None:
    """Executors ran out of memory or died where more memory within the budget is no fix: the memory is at the budget
    already, or a job with no join failed before a single task finished, which in the train aggregations marked one
    key too large for any executor."""
    if not _executors_exhausted(evidence):
        return None
    at_budget = evidence.configuration[MEMORY_PARAMETER] == evidence.budget
    stuck = not evidence.joins() and evidence.number("tasks_succeeded") == 0
    return Escalate() if at_budget or stuck else None


RULES: tuple[Callable[[Evidence, ActionSpace], Action | None], ...] = (
    _broadcast_failed,
    _driver_cannot_hold_results,
    _result_limit,
    _hash_join_memory,
    _sort_merge_partitions,
    _memory_cannot_help,
)


def runbook_action(text: str, space: ActionSpace) -> Action:
    """The action of the first of :data:`RULES` that matches the evidence of user message ``text``, else the current
    configuration with the executor memory at the budget. Raises as :func:`parse_evidence` does."""
    evidence = parse_evidence(text, space)
    for rule in RULES:
        if (action := rule(evidence, space)) is not None:
            return action
    return _changed(evidence, {MEMORY_PARAMETER: evidence.budget})
