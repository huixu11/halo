"""What one SparkPilot episode ended with, read from either of the two files an eval run writes. From an eval
trajectory, the tool calls that took effect are replayed on the recorded Spark runs, which gives the last rerun's
status, result, time and config. From an episode record of ``sparkpilot_service/evaluate.py``, the fields are the
Spark service's ``outcome()`` already. Either way ``sparkpilot_score`` must give the score the run paid."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_INVALID_KEY, REWARD_COMPONENTS_KEY
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY
from halo.environments.tasks.sparkpilot import SparkToolError, sparkpilot_score
from halo.environments.tasks.sparkpilot_service.client import CONFIG_OPTIONS, ReplaySparkToolsClient, ReplayTable
from halo.environments.tools.definitions import NativeToolCall
from halo.rewards.terms import OBJECTIVE_TERM_NAME, component_key

# How Halo words the result of a tool call that raised or named no tool; pinned by a test to the code that writes it.
TOOL_ERROR_PREFIX = "Error: "
MEMORY_KEY = "spark.executor.memory"
CORES_KEY = "spark.executor.cores"
_STATE_CHANGING_TOOLS = ("set_config", "apply_rewrite", "rerun", "escalate")
# What a played episode line of ``eval_env.py --save_trajectories`` holds, beyond its messages.
_EPISODE_FIELDS = ("id", "info")
_MEMORY_UNITS_GB = {"m": 1 / 1024, "g": 1.0}


@dataclass(frozen=True)
class EpisodeOutcome:
    """``score`` is the run's objective: ``sparkpilot_score`` of a completed episode, 0 of one that never answered.
    ``resource`` is executor memory in GB times executor cores of the last rerun, ``None`` without a rerun.
    ``successful_tool_calls`` is ``None`` when the run's file does not say how many calls ran without an error.
    ``fixable`` is whether some code and config within the start's memory budget gives the correct result; ``task``
    is ``failure`` for a start that failed and ``slow`` for one that ran correctly but slowly."""

    spark_job_id: str
    job: str
    start_fault: str
    completed: bool
    final_status: str | None
    final_correct: bool
    final_job_wall_s: float | None
    best_job_wall_s: float | None
    reruns: int
    config_changes: int
    rewrite_changes: int
    resource: float | None
    tool_calls: int
    successful_tool_calls: int | None
    score: float
    escalated: bool = False
    fixable: bool = True
    task: str = "failure"


def executor_resource(config: Mapping[str, str]) -> float:
    """Executor memory in GB times executor cores of a recorded config."""
    memory = config[MEMORY_KEY]
    return float(memory[:-1]) * _MEMORY_UNITS_GB[memory[-1]] * int(config[CORES_KEY])


def smallest_executor_resource() -> float:
    """The cheapest executor the config grid allows."""
    memories = [executor_resource({MEMORY_KEY: m, CORES_KEY: "1"}) for m in CONFIG_OPTIONS[MEMORY_KEY][2]]
    return min(memories) * min(CONFIG_OPTIONS[CORES_KEY][2])


def build_episode_outcome(
    outcome: Mapping[str, Any], *, completed: bool, tool_calls: int, successful_tool_calls: int | None
) -> EpisodeOutcome:
    """``outcome`` is the Spark service's ``outcome()`` of the episode's session."""
    final_config = outcome["final_config"]
    return EpisodeOutcome(
        spark_job_id=outcome["job_id"],
        job=outcome["job"],
        start_fault=outcome["start_fault"],
        completed=completed,
        final_status=outcome["final_status"],
        final_correct=outcome["final_correct"],
        final_job_wall_s=outcome["final_job_wall_s"],
        best_job_wall_s=outcome["best_job_wall_s"],
        reruns=outcome["reruns"],
        config_changes=outcome["config_changes"],
        rewrite_changes=outcome["rewrite_changes"],
        resource=executor_resource(final_config) if final_config else None,
        tool_calls=tool_calls,
        successful_tool_calls=successful_tool_calls,
        score=sparkpilot_score(outcome) if completed else 0.0,
        escalated=bool(outcome.get("escalated")),
        fixable=outcome.get("fixable", True),
        task=outcome.get("task", "failure"),
    )


def executed_tool_calls(messages: Sequence[Mapping[str, Any]]) -> list[tuple[NativeToolCall, bool]]:
    """Every tool call the environment answered, in order, with whether it ran without an error."""
    results = {m["tool_call_id"]: m.get("content") or "" for m in messages if m["role"] == "tool"}
    calls = []
    for message in messages:
        for raw in message.get("tool_calls") or ():
            call = NativeToolCall.from_openai_format(raw)
            if call.id in results:
                calls.append((call, not results[call.id].startswith(TOOL_ERROR_PREFIX)))
    return calls


async def replay_episode(
    client: ReplaySparkToolsClient, episode: Mapping[str, Any], session_id: str
) -> EpisodeOutcome:
    """Raises ``ValueError`` when a call the trajectory records as run is refused here, or when the replayed score
    is not the objective the run paid: the table or ``replay_seed`` is not the run's. Also when the episode records
    no objective, since its replay then has nothing to be checked against."""
    job_id = episode["id"]
    ids = {"job_id": job_id, "session_id": session_id}
    calls = executed_tool_calls(episode["messages"])
    reruns = 0
    try:
        for call, succeeded in calls:
            if not succeeded or call.name not in _STATE_CHANGING_TOOLS:
                continue
            if call.name == "rerun":
                reruns += 1
                await client.rerun(**ids, idempotency_key=str(reruns))
            else:
                await getattr(client, call.name)(**ids, **call.arguments)
        outcome = client.outcome(**ids)
    except SparkToolError as e:
        raise ValueError(f"episode {job_id!r} does not replay on this table: {e}") from e
    finally:
        await client.release(session_id=session_id)

    info = episode["info"]
    replayed = build_episode_outcome(
        outcome,
        completed=bool(info.get(COMPLETED_KEY)),
        tool_calls=len(calls),
        successful_tool_calls=sum(succeeded for _, succeeded in calls),
    )
    paid = (info.get(REWARD_COMPONENTS_KEY) or {}).get(component_key(OBJECTIVE_TERM_NAME))
    if paid is None:
        raise ValueError(
            f"episode {job_id!r} records no objective, so its replay cannot be checked against the run: score a run "
            "whose reward config has the environment term"
        )
    if not math.isclose(paid, replayed.score, abs_tol=1e-9):
        raise ValueError(
            f"episode {job_id!r} replays to a score of {replayed.score}, the run paid {paid}: pass the run's "
            "replay_seed and replay table"
        )
    return replayed


def read_episodes(path: str) -> list[dict[str, Any]]:
    """The episode lines of a trajectory JSONL written by ``eval_env.py --save_trajectories``."""
    with open(path) as f:
        lines = [json.loads(line) for line in f if line.strip()]
    return [line for line in lines if line.get("type") == "episode"]


def replay_episodes(
    episodes: Iterable[Mapping[str, Any]], table: ReplayTable, *, replay_seed: int = 0
) -> tuple[list[EpisodeOutcome], dict[str, int]]:
    """The outcomes of the graded episodes, and how many were left out: ``generation_errors`` (the driver lost the
    episode) and ``invalid`` (the Spark service failed). Neither is the model's result, so neither is scored.
    Raises ``ValueError`` as ``replay_episode`` does, and for an episode line with no ``id`` or ``info``."""
    client = ReplaySparkToolsClient(table, replay_seed=replay_seed)
    left_out = {"generation_errors": 0, "invalid": 0}

    async def replay_all() -> list[EpisodeOutcome]:
        outcomes = []
        try:
            for position, episode in enumerate(episodes):
                if episode.get(GENERATION_ERROR_KEY) or "messages" not in episode:
                    left_out["generation_errors"] += 1
                    continue
                missing = [name for name in _EPISODE_FIELDS if name not in episode]
                if missing:
                    raise ValueError(
                        f"episode line {position + 1} is not one of eval_env.py --save_trajectories: "
                        f"no {', '.join(missing)}"
                    )
                if episode["info"].get(EPISODE_INVALID_KEY):
                    left_out["invalid"] += 1
                else:
                    outcomes.append(await replay_episode(client, episode, session_id=str(position)))
        finally:
            await client.aclose()
        return outcomes

    return asyncio.run(replay_all()), left_out


# What a graded line of ``sparkpilot_service/evaluate.py --out`` holds, beyond the Spark service's outcome fields.
_RECORD_FIELDS = ("spark_job_id", "job", "fault", "completed", "tool_calls", "score")


def outcome_of_record(record: Mapping[str, Any]) -> EpisodeOutcome:
    """Raises ``ValueError`` when the line is not a graded episode record, or when its score is not what
    ``sparkpilot_score`` gives its own fields."""
    missing = [name for name in _RECORD_FIELDS if name not in record]
    if missing:
        raise ValueError(f"not a graded episode record of sparkpilot_service/evaluate.py: no {', '.join(missing)}")
    outcome = build_episode_outcome(
        {**record, "job_id": record["spark_job_id"], "start_fault": record["fault"]},
        completed=bool(record["completed"]),
        tool_calls=record["tool_calls"],
        successful_tool_calls=record.get("successful_tool_calls"),
    )
    if not math.isclose(record["score"], outcome.score, abs_tol=1e-9):
        raise ValueError(
            f"episode {outcome.spark_job_id!r} records a score of {record['score']}, its fields give {outcome.score}"
        )
    return outcome


def read_episode_records(path: str) -> tuple[list[EpisodeOutcome], dict[str, int]]:
    """The outcomes of the graded lines of ``sparkpilot_service/evaluate.py --out``, and how many lines were left
    out, counted as ``replay_episodes`` counts them: ``generation_errors`` (the policy server lost the episode)
    and ``invalid`` (the Spark service failed)."""
    with open(path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    left_out = {"generation_errors": 0, "invalid": 0}
    outcomes = []
    for record in records:
        if record.get("invalid"):
            left_out["invalid"] += 1
        elif "error" in record:
            left_out["generation_errors"] += 1
        else:
            outcomes.append(outcome_of_record(record))
    return outcomes, left_out
