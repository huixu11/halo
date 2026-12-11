"""Evaluate a served policy on SparkPilot: run whole episodes on a dataset split, grade them as training does, and
summarize fixes, score, Spark job time, escalation and tool use, overall, per job and per starting fault. Records,
resume and the summary's fields are described in
agent-docs/training-methods/async-grpo/environments/tasks/sparkpilot.md#evaluation.
"""

import argparse
import asyncio
import json
import os
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_INVALID_KEY
from halo.environments.episodes.messages import Trajectory
from halo.environments.rollouts.episode_loop import describe_exception
from halo.environments.tasks.sparkpilot import SparkInfraError, SparkPilotEnvironment, sparkpilot_score
from halo.environments.tools.accounting import SUCCESSFUL_TOOL_CALLS_KEY, TOTAL_TOOL_CALLS_KEY

from .client import EVAL_PATH, build_environment
from .offline import (
    Policy,
    is_request_fault,
    openai_policy,
    require_distinct_job_ids,
    verify_run_settings,
    watch_tool_parser,
)

EXECUTION = {
    "replay": "replay: each rerun returned a run recorded on real Spark; no Spark ran during the evaluation",
    "live": "live: each rerun ran the job on real Spark",
}
# A slow start counts as fixed once its last correct rerun is within this factor of the best time, about the
# 90th percentile of the max/min spread of one cell's recorded repeats.
SLOW_FIXED_FACTOR = 1.2
# Outcome fields copied into an episode record.
_OUTCOME_FIELDS = (
    "final_status",
    "final_correct",
    "final_job_wall_s",
    "best_job_wall_s",
    "start_job_wall_s",
    "start_cell_job_wall_s",
    "final_config",
    "final_rewrite",
    "reruns",
    "config_changes",
    "rewrite_changes",
    "spark_seconds",
    "memory_budget",
    "fixable",
    "escalated",
)


def _graded(env: SparkPilotEnvironment, trajectory: Trajectory, record: dict[str, Any]) -> dict[str, Any]:
    """``record`` with the episode's counts, outcome fields and ``score``, as training grades the trajectory."""
    completed = bool(trajectory.info.get(COMPLETED_KEY))
    record.update(
        completed=completed,
        truncated=trajectory.truncated,
        invalid=bool(trajectory.info.get(EPISODE_INVALID_KEY)),
        turns=trajectory.num_turns,
        tool_calls=trajectory.info.get(TOTAL_TOOL_CALLS_KEY, 0),
        successful_tool_calls=trajectory.info.get(SUCCESSFUL_TOOL_CALLS_KEY, 0),
        reward=trajectory.total_reward,
    )
    try:
        outcome = env.client.outcome(**SparkPilotEnvironment._trajectory_ids(trajectory))
    except SparkInfraError as e:
        record.update(invalid=True, error=f"SparkInfraError: {e}")
    else:
        record.update({key: outcome.get(key) for key in _OUTCOME_FIELDS})
        record["score"] = sparkpilot_score(outcome) if completed and not record["invalid"] else 0.0
    return record


async def run_episode(
    env: SparkPilotEnvironment, row: dict[str, Any], policy: Policy, sample: int = 0
) -> dict[str, Any]:
    """One episode of ``row`` under ``policy``, graded as training grades it: ``score`` is the environment's grade
    (``sparkpilot_score`` of a completed episode, else 0) and ``reward`` adds any shaping configured on it. An episode
    a request fault ended is graded unfinished and names the fault in ``request_fault``; one another policy error
    ended holds only ``error``. An error the environment raises propagates."""
    record: dict[str, Any] = {
        "spark_job_id": row["spark_job_id"],
        "task": row["task"],
        "job": row.get("job"),
        "fault": row.get("fault"),
        "sample": sample,
    }
    tools = env.get_tools_schema()
    (episode_id,), (step,) = await env.reset_async([row["prompt"]], [{"spark_job_id": row["spark_job_id"]}])
    try:
        while not step.done:
            try:
                (turn,) = await policy(step.observation, tools, 1)
            except Exception as e:  # the policy server failed: record the episode, keep evaluating
                if not is_request_fault(e):
                    record["error"] = describe_exception(e)
                    return record
                record["request_fault"] = describe_exception(e)
                break
            (step,) = await env.step_async([episode_id], [turn.content], [turn.step_context()])
        return _graded(env, step.trajectory, record)
    finally:
        env.cleanup([episode_id])


def _mean(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None


def is_fixed(record: Mapping[str, Any]) -> bool:
    """Whether an episode is fixed: its last rerun was correct and it ended with a final answer, as the grade
    requires; a slow start also needs its last rerun within SLOW_FIXED_FACTOR of the best time. Reads the outcome's
    ``final_correct``, ``task``, ``final_job_wall_s`` and ``best_job_wall_s`` and the episode's ``completed``."""
    if not (record["final_correct"] and record["completed"]):
        return False
    return record.get("task") != "slow" or record["final_job_wall_s"] <= SLOW_FIXED_FACTOR * record["best_job_wall_s"]


def _group_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    graded = [r for r in records if "score" in r and not r.get("invalid")]
    correct = [r for r in graded if r.get("final_correct")]
    tool_calls = sum(r["tool_calls"] for r in graded)
    fixable = [r for r in graded if r.get("fixable", True)]
    unfixable = [r for r in graded if not r.get("fixable", True)]
    return {
        "episodes": len(records),
        "graded": len(graded),
        "lost": sum("error" in r and not r.get("invalid") for r in records),
        "invalid": sum(bool(r.get("invalid")) for r in records),
        "fixed_rate": _mean([float(is_fixed(r)) for r in graded]),
        "request_faults": sum("request_fault" in r for r in graded),
        "completed_rate": _mean([float(r["completed"]) for r in graded]),
        # Escalation is right exactly when no fix within the memory budget exists.
        "unfixable": len(unfixable),
        "escalation_recall": _mean([float(bool(r.get("escalated"))) for r in unfixable]),
        "false_escalation_rate": _mean([float(bool(r.get("escalated"))) for r in fixable]),
        "mean_score": _mean([r["score"] for r in graded]),
        "mean_reward": _mean([r["reward"] for r in graded]),
        "mean_turns": _mean([r["turns"] for r in graded]),
        "mean_tool_calls": _mean([r["tool_calls"] for r in graded]),
        # Pooled over the calls, not averaged per episode: an episode with no call carries no accuracy.
        "tool_call_accuracy": round(sum(r["successful_tool_calls"] for r in graded) / tool_calls, 4)
        if tool_calls
        else None,
        "mean_reruns": _mean([r["reruns"] for r in graded]),
        "mean_spark_seconds": _mean([r["spark_seconds"] for r in graded]),
        # Over the correct episodes only: a failed run's time says nothing about speed.
        "mean_final_job_wall_s": _mean([r["final_job_wall_s"] for r in correct if r.get("final_job_wall_s")]),
        "mean_best_job_wall_s": _mean([r["best_job_wall_s"] for r in correct if r.get("best_job_wall_s")]),
    }


def summarize(records: Sequence[dict[str, Any]], *, backend: str = "replay") -> dict[str, Any]:
    """Overall, per-task, per-job and per-starting-fault summaries; rates and means are over graded episodes (neither lost to
    a policy error nor graded invalid). An episode a request fault ended is graded, unfinished."""
    by_task, by_job, by_fault = defaultdict(list), defaultdict(list), defaultdict(list)
    for record in records:
        by_task[record.get("task")].append(record)
        by_job[record.get("job")].append(record)
        by_fault[record.get("fault")].append(record)
    return {
        "execution": EXECUTION.get(backend, backend),
        "overall": _group_summary(list(records)),
        "by_task": {str(task): _group_summary(rs) for task, rs in sorted(by_task.items(), key=lambda kv: str(kv[0]))},
        "by_job": {str(job): _group_summary(rs) for job, rs in sorted(by_job.items(), key=lambda kv: str(kv[0]))},
        "by_fault": {
            str(fault): _group_summary(rs) for fault, rs in sorted(by_fault.items(), key=lambda kv: str(kv[0]))
        },
    }


def _read(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


async def evaluate(
    rows: Sequence[dict[str, Any]],
    policy: Policy,
    out_path: str,
    *,
    env: SparkPilotEnvironment | None = None,
    samples: int = 1,
    concurrency: int = 16,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Run ``samples`` episodes per row, appending each to ``out_path`` and skipping those already there (a lost
    episode is retried); writes and returns the summary of every episode in the file. ``settings`` describes the run
    (``verify_run_settings``)."""
    require_distinct_job_ids(rows)
    verify_run_settings(out_path, settings)
    env = env or build_environment()
    kept = [r for r in _read(out_path) if "score" in r or r.get("invalid")]
    if len(kept) != len(_read(out_path)):  # drop lost episodes so they rerun
        with open(out_path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in kept)
    done = {(r["spark_job_id"], r["sample"]) for r in kept}
    todo = [(row, s) for row in rows for s in range(samples) if (row["spark_job_id"], s) not in done]
    semaphore, lock = asyncio.Semaphore(concurrency), asyncio.Lock()

    async def one(row: dict[str, Any], sample: int) -> None:
        async with semaphore:
            record = await run_episode(env, row, policy, sample)
        async with lock:
            with open(out_path, "a") as f:
                f.write(json.dumps(record) + "\n")
            status = record.get("error") or f"score {record.get('score')}, final {record.get('final_status')}"
            print(f"{record['spark_job_id']} #{sample}: {status}", flush=True)

    await asyncio.gather(*(one(row, s) for row, s in todo))
    summary = summarize(_read(out_path), backend=getattr(env.client, "backend", "replay"))
    with open(out_path + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint serving the policy")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--dataset", default=EVAL_PATH, help="SparkPilot dataset (default: the eval split)")
    parser.add_argument("--out", required=True, help="Episode records; the summary goes to <out>.summary.json")
    parser.add_argument("--samples", type=int, default=1, help="Episodes per dataset row")
    parser.add_argument("--concurrency", type=int, default=16, help="Episodes run at once")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate a random sample of this many rows")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--request-timeout", type=float, default=300.0, help="Seconds a policy request may take")
    parser.add_argument(
        "--env-kwargs", type=json.loads, default={}, help='JSON for build_environment, e.g. {"backend": "live"}'
    )
    args = parser.parse_args()

    with open(args.dataset) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit is not None:
        rows = random.Random(args.seed).sample(rows, min(args.limit, len(rows)))
    policy = watch_tool_parser(
        openai_policy(
            args.base_url,
            args.model,
            api_key=args.api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            request_timeout=args.request_timeout,
        )
    )
    settings = {
        key: getattr(args, key)
        for key in ("model", "dataset", "limit", "seed", "temperature", "max_tokens", "env_kwargs")
    }
    summary = asyncio.run(
        evaluate(
            rows,
            policy,
            args.out,
            env=build_environment(**args.env_kwargs),
            samples=args.samples,
            concurrency=args.concurrency,
            settings=settings,
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
