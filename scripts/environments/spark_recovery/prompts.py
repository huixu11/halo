"""The chat messages a model answers for one item showing one failed run of its start cell, the run a seed shows, and
the runs of an item that show distinct prompts. The messages hold the job's description and that run, never the
scenario id, the scenario's parameters or another run."""

from __future__ import annotations

import json

from scripts.environments.spark_recovery.action_space import (
    ESCALATE_ANSWER,
    MEMORY_PARAMETER,
    ActionSpace,
    Reconfigure,
)
from scripts.environments.spark_recovery.items import Item
from scripts.environments.spark_recovery.replay_table import ReplayTable, RunRecord, draw_key

USER_TEMPLATE = (
    "Job:\n{job}\n\n"
    "Current configuration:\n{configuration}\n\n"
    "Executor memory budget: {budget}\n\n"
    "What went wrong:\n{failure}\n\n"
    "Runtime metrics:\n{metrics}"
)
METRIC_LINE = "{name}: {value}"
NO_METRICS = "none recorded"


def start_runs(table: ReplayTable, item: Item) -> tuple[RunRecord, ...]:
    """The runs of ``item``'s start cell, ordered by repeat. Raises when one succeeded, since an item starts from a
    cell with no successful run."""
    runs = table.cell_runs(item.scenario_id, item.start_config)
    if any(run.succeeded for run in runs):
        raise ValueError(f"item {item.item_id} starts from a configuration with a successful run")
    return runs


def shown_run(table: ReplayTable, item: Item, seed: int) -> RunRecord:
    """The run of :func:`start_runs` that ``seed`` shows: ``sample_run`` with the draw key of ``seed`` and the item
    id. Raises as :func:`start_runs` does."""
    start_runs(table, item)
    return table.sample_run(item.scenario_id, item.start_config, draw_key(seed, item.item_id))


def _system_text(space: ActionSpace) -> str:
    allowed = "\n".join(f"{name}: {', '.join(values)}" for name, values in space.parameters.items())
    template = json.dumps(dict.fromkeys(space.parameters, "..."))
    return (
        "You tune Apache Spark jobs. A job failed under its current configuration. Answer with a new configuration "
        f"that makes it succeed and run as fast as possible, with {MEMORY_PARAMETER} at most the executor memory "
        "budget.\n\n"
        f"Each parameter takes one of its allowed values:\n{allowed}\n\n"
        "Answer with one JSON object holding every parameter above, each value one of its allowed values written as "
        f"a string:\n{template}\n"
        "When no configuration within the budget can make the job succeed, answer "
        f"{json.dumps(ESCALATE_ANSWER)} instead."
    )


def _failure_text(run: RunRecord) -> str:
    if run.status == "timeout":
        lines = ["The job timed out: it did not finish within its time limit."]
    elif run.status == "wrong_output":
        lines = ["The job finished, but its output was wrong."]
    else:
        lines = ["The job failed."]
    if run.error_class is not None:
        lines.append(f"Error class: {run.error_class}")
    if run.error_summary is not None:
        lines.append(f"Error summary: {run.error_summary}")
    return "\n".join(lines)


def _user_text(table: ReplayTable, item: Item, run: RunRecord) -> str:
    metrics = "\n".join(METRIC_LINE.format(name=name, value=value) for name, value in run.metrics.items())
    return USER_TEMPLATE.format(
        job=table.require_scenario(item.scenario_id).description,
        configuration=table.space.format_action(Reconfigure(item.start_config)),
        budget=item.budget,
        failure=_failure_text(run),
        metrics=metrics or NO_METRICS,
    )


def build_messages(table: ReplayTable, item: Item, run: RunRecord) -> list[dict[str, str]]:
    """The system and user messages of ``item`` showing ``run``; raises unless ``run`` is one of its
    :func:`start_runs`."""
    if run not in start_runs(table, item):
        raise ValueError(f"the run shown for item {item.item_id} is not a run of its start cell")
    return [
        {"role": "system", "content": _system_text(table.space)},
        {"role": "user", "content": _user_text(table, item, run)},
    ]


def distinct_prompt_runs(table: ReplayTable, item: Item) -> list[RunRecord]:
    """The runs of ``item``'s start cell in repeat order, less each run whose messages repeat an earlier run's: two
    runs that read alike show one prompt, the earlier repeat's. Raises as :func:`start_runs` does."""
    runs: dict[str, RunRecord] = {}
    for run in start_runs(table, item):
        runs.setdefault(json.dumps(build_messages(table, item, run)), run)
    return list(runs.values())
