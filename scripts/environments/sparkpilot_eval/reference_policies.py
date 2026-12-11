"""Two policies that need no model, played on the recorded Spark runs to bound and check the report card:
``rerun_only`` changes nothing and reruns once (the floor: it fixes what a transient fault broke), ``best_known``
switches to the code and config with the job's best recorded time within the start's memory budget, and escalates
where none gives the correct result (the ceiling the speed ratio measures against)."""

from __future__ import annotations

import asyncio
import statistics
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from halo.environments.tasks.sparkpilot_service.client import (
    CONFIG_OPTIONS,
    MEMORY_KEY,
    ReplaySparkToolsClient,
    ReplayTable,
    memory_rank,
    parse_job_id,
    to_grid_value,
)
from scripts.environments.sparkpilot_eval.episode_outcomes import EpisodeOutcome, build_episode_outcome

# Plays one episode on (client, job_id, session_id) and returns the number of tool calls it made.
Policy = Callable[[ReplaySparkToolsClient, str, str], Awaitable[int]]


def best_known_cell(
    table: ReplayTable, job: str, memory_budget: str | None = None
) -> tuple[str, dict[str, str]] | None:
    """The rewrite and config of the cell whose median correct time is the job's ``best_within_budget`` under
    ``memory_budget`` (none: the largest memory), among cells that give the correct result in most of their runs and
    whose executor memory is within the budget; None where no cell is."""
    budget = memory_rank(memory_budget or CONFIG_OPTIONS[MEMORY_KEY][2][-1])
    best: tuple[float, str, dict[str, str]] | None = None
    for (cell_job, rewrite, _), records in table.by_cell.items():
        if cell_job != job or memory_rank(records[0]["config"][MEMORY_KEY]) > budget:
            continue
        correct = [
            r["job_wall_s"]
            for r in records
            if r["status"] == "success" and r["output_checksum"] == table.reference_checksum[job]
        ]
        if len(correct) * 2 > len(records):
            median = statistics.median(correct)
            if best is None or median < best[0]:
                best = (median, rewrite, records[0]["config"])
    return None if best is None else (best[1], dict(best[2]))


def _typed_value(key: str, grid_value: str) -> Any:
    """The ``set_config`` value the Spark service stores as ``grid_value``."""
    return next(choice for choice in CONFIG_OPTIONS[key][2] if to_grid_value(key, choice) == grid_value)


async def rerun_only(client: ReplaySparkToolsClient, job_id: str, session_id: str) -> int:
    await client.rerun(job_id=job_id, session_id=session_id, idempotency_key="1")
    return 1


async def best_known(client: ReplaySparkToolsClient, job_id: str, session_id: str) -> int:
    record_id, memory_budget = parse_job_id(job_id)
    start = client.table.by_record[record_id]
    ids = {"job_id": job_id, "session_id": session_id}
    cell = best_known_cell(client.table, start["job"], memory_budget)
    if cell is None:
        await client.escalate(**ids, reason="No code and config within the memory budget gives the correct result.")
        return 1
    rewrite, config = cell
    calls = 1
    if rewrite != (start.get("rewrite") or "none"):
        await client.apply_rewrite(**ids, rewrite=rewrite)
        calls += 1
    for key, value in config.items():
        if value != start["config"][key]:
            await client.set_config(**ids, key=key, value=_typed_value(key, value))
            calls += 1
    await client.rerun(**ids, idempotency_key="1")
    return calls


REFERENCE_POLICIES: dict[str, Policy] = {"rerun_only": rerun_only, "best_known": best_known}


def play_reference_policy(
    policy: Policy, rows: Sequence[Mapping[str, Any]], table: ReplayTable, *, replay_seed: int = 0
) -> list[EpisodeOutcome]:
    """One episode per dataset row (its ``spark_job_id``), each completed and with no failed tool call."""
    client = ReplaySparkToolsClient(table, replay_seed=replay_seed)

    async def play_all() -> list[EpisodeOutcome]:
        outcomes = []
        try:
            for position, row in enumerate(rows):
                ids = {"job_id": row["spark_job_id"], "session_id": str(position)}
                try:
                    calls = await policy(client, **ids)
                    outcomes.append(
                        build_episode_outcome(
                            client.outcome(**ids), completed=True, tool_calls=calls, successful_tool_calls=calls
                        )
                    )
                finally:
                    await client.release(session_id=ids["session_id"])
        finally:
            await client.aclose()
        return outcomes

    return asyncio.run(play_all())
