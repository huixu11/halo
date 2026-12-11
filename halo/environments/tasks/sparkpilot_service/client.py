"""SparkToolsClient for Halo's SparkPilotEnvironment. Contract: API.md; record fields: SCHEMA.md.

  job_id      a replay-table record_id of a failed run, "{job}|{cell_id}|r{run_idx}", optionally followed by
              "|budget:<executor memory>" (dataset column `spark_job_id`): the immutable starting scenario,
              shared by every rollout of a GRPO group.
  session_id  one episode; all per-episode state is keyed by it.
  tools       get_summary, show_plan, inspect_skew, set_config, apply_rewrite (fixed menu,
              grid.REWRITES), rerun, escalate.
  budget      a cap on spark.executor.memory: set_config refuses more, and the best time and whether the job
              can be fixed at all are taken within it; escalate is right exactly when it cannot.
  rerun       backend "replay": a recorded run of (job, current rewrite, current config), picked by
              (replay_seed, job_id, rerun number, rewrite, config) only -> reproducible.
              backend "live": runs Spark through runner.run_one.
              Idempotent per (session_id, idempotency_key); optional budgets (max_reruns, max_spark_seconds).
  faults      a starting run may have had an injected fault (grid.FAULTS); reruns never do.

Copied from the spark-recorder project, which records the replay data (data/) on Modal.
build_environment() is what Halo registers as environment type "sparkpilot".
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import statistics
from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

from halo.environments.tasks.sparkpilot import (
    SparkConfigOption,
    SparkInfraError,
    SparkToolError,
    resolve_config_value,
)

from .grid import FIXED_CONF, GRID, REWRITES, cell_id, variants
from .plans import PLAN_KEYS, plan_key


class SparkReplayMiss(SparkInfraError):
    """Infra gap (unknown job, no recorded run or plan, Spark did not start), not the model's fault."""


MEMORY_KEY = "spark.executor.memory"
_BUDGET_MARK = "|budget:"


# key -> (Halo value_type, description, choices). Exactly the grid: every reachable config is recorded.
CONFIG_OPTIONS: dict[str, tuple[str, str, tuple]] = {
    "spark.executor.memory": ("string", "Heap of each executor JVM", ("512m", "1g", "2g")),
    "spark.executor.cores": (
        "integer",
        "Cores per executor; the worker has 4 cores, so 1 -> up to 4 executors, 4 -> one",
        (1, 2, 4),
    ),
    "spark.sql.shuffle.partitions": ("integer", "Partitions after a shuffle (join/aggregation)", (4, 32, 200)),
    "spark.sql.adaptive.enabled": ("boolean", "Adaptive query execution (re-plans at run time)", (False, True)),
    "spark.sql.autoBroadcastJoinThreshold": (
        "string",
        "Max estimated table size to broadcast in a join; -1 disables broadcast joins",
        ("-1", "10m", "512m"),
    ),
    "spark.driver.maxResultSize": ("string", "Max total size of results sent back to the driver", ("64m", "1g")),
}


def memory_rank(memory: str) -> int:
    """A grid memory value's place in ascending order; raises on a value off the grid."""
    return GRID[MEMORY_KEY].index(memory)


def scenario_id(record_id: str, memory_budget: Optional[str] = None) -> str:
    """The job_id of a starting run under an executor-memory budget (None: no budget)."""
    return record_id if memory_budget is None else f"{record_id}{_BUDGET_MARK}{memory_budget}"


def parse_job_id(job_id: str) -> tuple[str, Optional[str]]:
    """(record_id, memory budget or None) of a job_id; raises SparkReplayMiss on a budget off the grid."""
    record_id, _, budget = job_id.partition(_BUDGET_MARK)
    if not budget:
        return record_id, None
    if budget not in GRID[MEMORY_KEY]:
        raise SparkReplayMiss(f"Unknown executor memory budget {budget!r} in Spark job {job_id!r}")
    return record_id, budget


def _as_grid(value: Any) -> str:
    return ("true" if value else "false") if type(value) is bool else str(value)


assert (
    all(sorted(map(_as_grid, c)) == sorted(GRID[k]) for k, (_, _, c) in CONFIG_OPTIONS.items())
    and CONFIG_OPTIONS.keys() == GRID.keys()
), "CONFIG_OPTIONS and grid.GRID disagree"

_TYPES = {"string": str, "integer": int, "boolean": bool}

JOB_DESCRIPTIONS = {
    "agg_skew": "Groups 4M rows (key k, 65-char string v) by k, collects every v of a key into a sorted list, "
    "then counts and checksums the result.",
    "collect_big": "Builds 1M rows (id + 128-char string) and collects them all back to the driver.",
    "broadcast_join": "Joins a 10M-row fact table with a 2M-row dimension table (two long string columns) "
    "on k, then counts and checksums the joined rows.",
    "shuffle_agg": "Sums 8M events (key k, category c, value x) per (k, c), then per k, and checksums the "
    "per-k totals.",
    "small_dim_join": "Joins a 6M-row fact table (with a 64-char payload) with a 10k-row dimension table on k, "
    "then counts and checksums the joined rows.",
}


def halo_config_options() -> dict:
    """CONFIG_OPTIONS as Halo SparkConfigOption objects."""
    return {
        k: SparkConfigOption(value_type=t, description=d, choices=() if t == "boolean" else c)
        for k, (t, d, c) in CONFIG_OPTIONS.items()
    }


def halo_rewrite_options() -> list[str]:
    """Every job's code variants, "none" first: the apply_rewrite enum."""
    return list(dict.fromkeys(name for job in REWRITES for name in variants(job)))


def to_rewrite(job: str, rewrite: Any) -> str:
    """Validate an apply_rewrite argument against the job's menu."""
    options = variants(job)
    if not isinstance(rewrite, str) or rewrite not in options:
        raise SparkToolError(f"apply_rewrite: rewrite must be one of {options}, got {rewrite!r}")
    return rewrite


def to_grid_value(key: str, value: Any) -> str:
    """Validate a tool value, typed or text that ``resolve_config_value`` reads as typed; return the table's string
    form."""
    if key not in CONFIG_OPTIONS:
        raise SparkToolError(f"set_config: key {key!r} is not allowlisted")
    vtype, _, choices = CONFIG_OPTIONS[key]
    value = resolve_config_value(vtype, value)
    if type(value) is not _TYPES[vtype]:
        raise SparkToolError(f"set_config: {key} must be {vtype}, got {type(value).__name__}")
    if value not in choices:
        raise SparkToolError(f"set_config: {key} must be one of {choices}")
    return _as_grid(value)


# --------------------------------------------------------------------------- replay table
def _variant(rec: dict) -> tuple[str, str]:
    return rec.get("rewrite") or "none", rec.get("fault") or "none"


class ReplayTable:
    """Recorded runs by record_id and, without fault, by (job, rewrite, cell_id); plans by plan_key; skew
    stats by (job, rewrite); per-job reference checksum, best time and recorded data (seed, scale).
    Runs with an injected fault are starting runs only: a rerun never returns one."""

    def __init__(self, records, plans=None, skew=None):
        self.by_record: dict[str, dict] = {}
        self.by_cell: dict[tuple[str, str, str], list[dict]] = {}
        data: dict[str, set] = {}
        for r in records:
            if r.get("status") == "infra_error":  # Spark never started: not an outcome
                continue
            self.by_record[r["record_id"]] = r
            rewrite, fault = _variant(r)
            if fault == "none":
                self.by_cell.setdefault((r["job"], rewrite, r["cell_id"]), []).append(r)
            data.setdefault(r["job"], set()).add(
                (r.get("seed") or 0, float((r.get("job_params") or {}).get("scale", 1.0)))
            )
        bad = {j: sorted(d) for j, d in data.items() if len(d) > 1}
        if bad:
            raise ValueError(f"replay table mixes seeds/scales {bad}; checksums would not compare")
        self.data_params: dict[str, tuple[int, float]] = {j: d.pop() for j, d in data.items()}
        self.plans: dict[str, str] = {p["plan_key"]: p["plan"] for p in plans or ()}
        self.skew: dict[tuple[str, str], dict] = {}
        for k in skew or ():
            if k["job"] in self.data_params and (k["seed"], float(k["scale"])) != self.data_params[k["job"]]:
                raise ValueError(f"skew stats of {k['job']} are for other data than the replay table")
            self.skew[(k["job"], k["rewrite"])] = k

        # The original code defines the correct result; rewrites that keep it reproduce this checksum.
        sums: dict[str, Counter] = {j: Counter() for j in data}
        for (job, rewrite, _), recs in self.by_cell.items():
            recs.sort(key=lambda r: r["run_idx"])
            if rewrite == "none":
                sums[job].update(r["output_checksum"] for r in recs if r["status"] == "success")
        self.reference_checksum = {j: (c.most_common(1)[0][0] if c else None) for j, c in sums.items()}
        # Best median time of a cell that is correct in most of its runs, per job and executor-memory budget:
        # None where no code and config within the budget fixes the job.
        self.best_within_budget: dict[tuple[str, str], Optional[float]] = {
            (job, budget): None for job in data for budget in GRID[MEMORY_KEY]
        }
        # Median time of each cell that is correct in most of its runs.
        self.correct_cell_job_wall_s: dict[tuple[str, str, str], float] = {}
        for (job, rewrite, cid), recs in self.by_cell.items():
            ok = [
                r["job_wall_s"]
                for r in recs
                if r["status"] == "success" and r["output_checksum"] == self.reference_checksum[job]
            ]
            if len(ok) * 2 > len(recs):
                m = self.correct_cell_job_wall_s[(job, rewrite, cid)] = statistics.median(ok)
                rank = memory_rank(recs[0]["config"][MEMORY_KEY])
                for budget in GRID[MEMORY_KEY][rank:]:
                    best = self.best_within_budget[(job, budget)]
                    self.best_within_budget[(job, budget)] = m if best is None else min(best, m)
        self.best_job_wall_s: dict[str, Optional[float]] = {
            job: self.best_within_budget[(job, GRID[MEMORY_KEY][-1])] for job in data
        }

    def start_task(self, start: dict) -> str:
        """The start's task: slow when it ran correctly, failure otherwise."""
        correct = start["status"] == "success" and start["output_checksum"] == self.reference_checksum[start["job"]]
        return "slow" if correct else "failure"

    def find_best_cell(self, job: str, budget: str) -> Optional[tuple[str, str]]:
        """The (rewrite, cell id) of the first cell whose executor memory is within ``budget`` and whose median correct
        time is ``job``'s ``best_within_budget`` there; None where no code and config within the budget fixes it.
        Raises when no cell holds that time."""
        best = self.best_within_budget[(job, budget)]
        if best is None:
            return None
        for (cell_job, rewrite, cid), median in self.correct_cell_job_wall_s.items():
            config = self.by_cell[(cell_job, rewrite, cid)][0]["config"]
            if cell_job == job and median == best and memory_rank(config[MEMORY_KEY]) <= memory_rank(budget):
                return rewrite, cid
        raise RuntimeError(f"no cell of {job!r} within {budget} holds the best time {best} the replay table records")

    @classmethod
    def from_files(
        cls, replay_paths, plans_path: Optional[str] = None, skew_path: Optional[str] = None
    ) -> ReplayTable:
        def read(p):
            with gzip.open(p, "rt") if p.endswith(".gz") else open(p) as f:
                return [json.loads(line) for line in f if line.strip()]

        def optional(p):
            return read(p) if p and os.path.exists(p) else None

        paths = [replay_paths] if isinstance(replay_paths, str) else replay_paths
        return cls([r for p in paths for r in read(p)], optional(plans_path), optional(skew_path))


# --------------------------------------------------------------------------- text the model sees
def _mib(b):
    return "n/a" if b is None else f"{b / 2**20:.1f} MiB"


def format_run(rec: dict) -> tuple[list[str], list[str]]:
    """(outcome lines, metric lines) of one run."""
    m = rec.get("metrics") or {}
    if rec["status"] == "success":
        out = [
            f"SUCCEEDED in {rec['job_wall_s']}s, {rec['output_rows']} output rows, checksum {rec['output_checksum']}"
        ]
    else:
        took = f" after {rec['job_wall_s']}s" if rec.get("job_wall_s") is not None else ""
        out = [("TIMED OUT" if rec["status"] == "timeout" else "FAILED") + took]
        if rec.get("error_summary"):
            out.append(f"Error: {rec['error_summary']}")
        if rec.get("executor_log_signals"):
            out.append("Executor log: " + "; ".join(rec["executor_log_signals"]))
        fs = m.get("failed_stage")
        if fs:
            out.append(
                f"Failed stage: {fs.get('stage_id')} (attempt {fs.get('attempt')}) "
                f'"{fs.get("name")}", {fs.get("num_tasks")} tasks'
            )
    if not m.get("event_log_found"):
        return out, []
    reasons = ", ".join(f"{k} {v}" for k, v in sorted((m.get("task_end_reasons") or {}).items()))
    removed = m.get("executor_removed_reasons") or []
    t = m.get("task_run_time_ms") or {}
    met = [
        f"Jobs {m.get('num_jobs')} ({m.get('num_failed_jobs')} failed), stages {m.get('num_stages')} "
        f"({m.get('num_failed_stages')} failed), tasks {m.get('num_tasks')} "
        f"({m.get('num_failed_tasks')} failed: {reasons or 'n/a'})",
        f"Executors: {m.get('executors_added')} added, {m.get('executors_removed')} removed"
        + (f" ({'; '.join(removed[:3])})" if removed else ""),
        f"Task time ms: sum {t.get('sum')}, p50 {t.get('p50')}, p95 {t.get('p95')}, max {t.get('max')}; "
        f"GC total {m.get('gc_time_ms_sum')} ms",
        f"Memory: peak execution memory per task {_mib(m.get('peak_execution_memory_max_bytes'))}, "
        f"executor peak heap {_mib(m.get('executor_peak_jvm_heap_bytes'))}, "
        f"driver peak heap {_mib(m.get('driver_peak_jvm_heap_bytes'))}",
        f"Spill: memory {_mib(m.get('memory_bytes_spilled'))}, disk {_mib(m.get('disk_bytes_spilled'))}; "
        f"shuffle read {_mib(m.get('shuffle_read_bytes'))}, write {_mib(m.get('shuffle_write_bytes'))}; "
        f"results to driver {_mib(m.get('result_size_bytes_sum'))}",
    ]
    if not m.get("event_log_complete"):
        met.append("(event log incomplete: the run was killed, metrics may be partial)")
    return out, met


# --------------------------------------------------------------------------- client
@dataclass
class _Session:
    job_id: str
    start: dict
    config: dict[str, str]  # current config: start + set_config edits
    rewrite: str  # current code variant: start + apply_rewrite
    last_run: dict  # the start run until the first rerun
    last_run_config: dict[str, str]
    last_run_rewrite: str
    reruns: list[tuple[int, dict]] = field(default_factory=list)  # (rerun number, record)
    by_key: dict[str, asyncio.Future] = field(default_factory=dict)
    config_changes: int = 0
    rewrite_changes: int = 0
    spark_seconds: float = 0.0  # total_wall_s of the reruns, for max_spark_seconds
    memory_budget: Optional[str] = None  # the highest spark.executor.memory set_config accepts
    escalation: Optional[str] = None  # the reason escalate gave

    @property
    def job(self) -> str:
        return self.start["job"]


def _code(rewrite: str) -> str:
    return "original" if rewrite == "none" else f"rewrite {rewrite}"


class ReplaySparkToolsClient:
    """Halo's SparkToolsClient. One per environment actor; concurrent episodes on one event loop are
    safe (state is per session and is changed before any await)."""

    BACKENDS = ("replay", "live")
    MAX_SESSIONS = 100_000  # LRU bound for sessions that are never released

    def __init__(
        self,
        table: ReplayTable,
        *,
        backend: str = "replay",
        replay_seed: int = 0,
        live: Optional[Callable] = None,
        max_reruns: Optional[int] = None,
        max_spark_seconds: Optional[float] = None,
    ):
        """backend: "replay" (recorded runs, no Spark) or "live" (every rerun runs Spark).
        replay_seed: which recorded repeat a replay rerun returns; same job_id + seed + calls -> same results.
        live: `async (job, config, rewrite, n, seed, scale) -> record`, default live_runner().
        max_reruns / max_spark_seconds: per-episode budgets (None = unlimited); spark seconds are the
        reruns' total_wall_s (JVM start included), checked before each rerun."""
        if backend not in self.BACKENDS:
            raise ValueError(f"backend must be one of {self.BACKENDS}, got {backend!r}")
        if type(replay_seed) is not int:
            raise ValueError(f"replay_seed must be an int, got {replay_seed!r}")
        if max_reruns is not None and (type(max_reruns) is not int or max_reruns < 1):
            raise ValueError(f"max_reruns must be a positive int or None, got {max_reruns!r}")
        if max_spark_seconds is not None and (type(max_spark_seconds) not in (int, float) or max_spark_seconds <= 0):
            raise ValueError(f"max_spark_seconds must be a positive number or None, got {max_spark_seconds!r}")
        self.table, self.backend, self.replay_seed = table, backend, replay_seed
        self.max_reruns, self.max_spark_seconds = max_reruns, max_spark_seconds
        self.live = live or (live_runner() if backend == "live" else None)
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._closed = False

    def _session(self, job_id: str, session_id: Optional[str]) -> _Session:
        if self._closed:
            raise SparkToolError("Spark service client is closed")
        sid = session_id or _implicit_session_id(job_id)
        s = self._sessions.get(sid)
        if s is None:
            record_id, budget = parse_job_id(job_id)
            start = self.table.by_record.get(record_id)
            if start is None:
                raise SparkReplayMiss(f"Unknown Spark job {job_id!r}")
            if budget is not None and memory_rank(start["config"][MEMORY_KEY]) > memory_rank(budget):
                raise SparkReplayMiss(f"Spark job {job_id!r} starts above its own memory budget")
            rewrite = _variant(start)[0]
            s = self._sessions[sid] = _Session(
                job_id,
                start,
                dict(start["config"]),
                rewrite,
                start,
                dict(start["config"]),
                rewrite,
                memory_budget=budget,
            )
            if len(self._sessions) > self.MAX_SESSIONS:
                self._sessions.popitem(last=False)
        elif s.job_id != job_id:
            raise SparkToolError("internal error: session belongs to another job")
        self._sessions.move_to_end(sid)
        return s

    def _budget_line(self, s: _Session) -> str:
        line = f"Reruns used: {len(s.reruns)}" + (f" of {self.max_reruns}" if self.max_reruns else "")
        if self.max_spark_seconds:
            line += f"; Spark time used: {s.spark_seconds:.1f}s of {self.max_spark_seconds:g}s"
        return line + "."

    async def get_summary(self, *, job_id: str, session_id: Optional[str] = None) -> str:
        s = self._session(job_id, session_id)
        code = f"Code: {_code(s.rewrite)}"
        if s.rewrite != s.last_run_rewrite:
            code += f"   (changed, last run used {_code(s.last_run_rewrite)})"
        lines = [
            f"Job: {s.job}. {JOB_DESCRIPTIONS.get(s.job, '')}".rstrip(),
            f"Cluster (fixed): {FIXED_CONF['spark.master']} = 1 worker, 4 cores, 4096 MB for executors; "
            f"driver memory {FIXED_CONF['spark.driver.memory']}; task retries "
            f"{FIXED_CONF['spark.task.maxFailures']}.",
            code,
            "Current config:",
        ]
        for k in GRID:
            changed = s.config[k] != s.last_run_config[k]
            lines.append(
                f"  {k} = {s.config[k]}" + (f"   (changed, last run used {s.last_run_config[k]})" if changed else "")
            )
        lines.append(f"Last run ({f'rerun #{s.reruns[-1][0]}' if s.reruns else 'initial run'}):")
        out, met = format_run(s.last_run)
        lines += ["  " + line for line in out + met]
        lines.append(self._budget_line(s))
        if s.memory_budget is not None:
            lines.append(
                f"Memory budget: {MEMORY_KEY} at most {s.memory_budget}. If no code and config within it can make "
                "the job produce its correct result, call escalate."
            )
        lines.append("Rewrites (apply_rewrite):")
        lines.append("  none: the original code.")
        lines += [f"  {name}: {desc}" for name, desc in REWRITES[s.job].items()]
        return "\n".join(lines)

    async def show_plan(self, *, job_id: str, session_id: Optional[str] = None) -> str:
        s = self._session(job_id, session_id)
        text = self.table.plans.get(plan_key(s.job, s.config, s.rewrite))
        if text is None:
            raise SparkReplayMiss("The plan for this config is not available.")
        knobs = ", ".join(f"{k}={s.config[k]}" for k in PLAN_KEYS)
        note = (
            " With adaptive execution on, this is the initial plan; it may change at run time."
            if s.config["spark.sql.adaptive.enabled"] == "true"
            else ""
        )
        return f"Physical plan under the current code ({_code(s.rewrite)}) and config ({knobs}).{note}\n{text}"

    async def inspect_skew(self, *, job_id: str, session_id: Optional[str] = None) -> str:
        s = self._session(job_id, session_id)
        k = self.table.skew.get((s.job, s.rewrite))
        if k is None:
            raise SparkReplayMiss("Key statistics for this job are not available.")
        n_parts = s.config["spark.sql.shuffle.partitions"]
        if not k["key"]:
            lines = [
                f"Code: {_code(s.rewrite)}. This job has no shuffle (no join or aggregation), so there is no key skew."
            ]
        else:
            rows = k["rows"]
            top = "; ".join(
                ", ".join(f"{c}={v}" for c, v in t["key"].items()) + f": {t['rows']:,} rows "
                f"({100 * t['rows'] / rows:.1f}%)"
                for t in k["top_keys"]
            )
            p = k["rows_per_partition"][n_parts]
            lines = [
                f"Key skew of the main shuffle, {k['key_description']}. Code: {_code(s.rewrite)}.",
                f"Input: {rows:,} rows, {k['distinct_keys']:,} distinct keys.",
                f"Top keys: {top}.",
                f"Rows per post-shuffle partition at spark.sql.shuffle.partitions={n_parts} (by key hash): "
                f"max {p['max']:,}, median {p['median']:,.0f}, min {p['min']:,}, {p['empty']} empty; the "
                f"largest holds {100 * p['max'] / rows:.1f}% of the rows, {p['max'] / max(p['median'], 1):.1f}x "
                f"the median.",
            ]
            if s.config["spark.sql.adaptive.enabled"] == "true":
                lines.append("Adaptive execution is on: Spark may coalesce small partitions at run time.")
        t = (s.last_run.get("metrics") or {}).get("task_run_time_ms") or {}
        if t.get("p50") is not None:
            ratio = f" (max = {t['max'] / max(t['p50'], 1):.1f}x p50)" if t.get("max") is not None else ""
            lines.append(f"Last run's tasks: p50 {t['p50']} ms, p95 {t.get('p95')} ms, max {t.get('max')} ms{ratio}.")
        return "\n".join(lines)

    async def set_config(self, *, job_id: str, key: str, value: Any, session_id: Optional[str] = None) -> str:
        s = self._session(job_id, session_id)
        new, old = to_grid_value(key, value), s.config.get(key)
        if key == MEMORY_KEY and s.memory_budget is not None and memory_rank(new) > memory_rank(s.memory_budget):
            raise SparkToolError(f"set_config: {key} = {new} is over this job's memory budget of {s.memory_budget}")
        if new == old:
            return f"{key} is already {new}. Nothing changed."
        s.config[key] = new
        s.config_changes += 1
        return f"Set {key} = {new} (was {old}). It takes effect on the next rerun."

    async def apply_rewrite(self, *, job_id: str, rewrite: str, session_id: Optional[str] = None) -> str:
        s = self._session(job_id, session_id)
        new, old = to_rewrite(s.job, rewrite), s.rewrite
        if new == old:
            return f"The code is already {_code(new)}. Nothing changed."
        s.rewrite = new
        s.rewrite_changes += 1
        return f"Code set to {_code(new)} (was {_code(old)}). It takes effect on the next rerun."

    async def rerun(self, *, job_id: str, idempotency_key: str, session_id: Optional[str] = None) -> str:
        s = self._session(job_id, session_id)
        if not isinstance(idempotency_key, str) or not idempotency_key:
            raise SparkToolError("internal error: rerun needs an idempotency key")
        fut = s.by_key.get(idempotency_key)
        if fut is None:  # first call with this key: check budgets, claim it, snapshot before any await
            if self.max_reruns is not None and len(s.by_key) >= self.max_reruns:
                raise SparkToolError(f"Rerun budget used up ({self.max_reruns} reruns). No more reruns.")
            if self.max_spark_seconds is not None and s.spark_seconds >= self.max_spark_seconds:
                raise SparkToolError(
                    f"Spark time budget used up ({s.spark_seconds:.1f}s of "
                    f"{self.max_spark_seconds:g}s). No more reruns."
                )
            fut = s.by_key[idempotency_key] = asyncio.get_running_loop().create_future()
            n, snapshot, rewrite = len(s.by_key), dict(s.config), s.rewrite
            try:
                rec = await self._run(s, snapshot, rewrite, n)
            except BaseException as e:  # a failed call does not consume the key
                del s.by_key[idempotency_key]
                fut.set_exception(e)
                fut.exception()  # retrieved: re-raised below
                raise
            s.reruns.append((n, rec))
            s.last_run, s.last_run_config, s.last_run_rewrite = rec, snapshot, rewrite
            s.spark_seconds += rec.get("total_wall_s") or 0.0
            fut.set_result((n, rec))
        n, rec = await asyncio.shield(fut)
        out, _ = format_run(rec)
        head = (
            f"Rerun #{n} with code {_code(_variant(rec)[0])}, "
            + ", ".join(f"{k}={v}" for k, v in rec["config"].items())
            + ":"
        )
        tail = [] if rec["status"] == "success" else ["Call get_summary for the full metrics."]
        return "\n".join([head, *out, *tail])

    async def escalate(self, *, job_id: str, reason: str, session_id: Optional[str] = None) -> str:
        s = self._session(job_id, session_id)
        if not isinstance(reason, str) or not reason.strip():
            raise SparkToolError("escalate: reason must be a nonempty string")
        s.escalation = reason.strip()
        return "Escalated to the on-call engineer with your reason. The episode ends here."

    async def _run(self, s: _Session, config: dict[str, str], rewrite: str, n: int) -> dict:
        if self.backend == "live":
            return await self.live(s.job, config, rewrite, n, *self.table.data_params[s.job])
        cid = cell_id(config)
        recs = self.table.by_cell.get((s.job, rewrite, cid))
        if not recs:
            raise SparkReplayMiss("No recorded run for this code and config; the Spark service cannot rerun it.")
        # Never depends on session ids or idempotency keys (Halo makes them random). Rerunning one config
        # twice in an episode (different n) can draw different repeats, keeping run-to-run variance.
        variant = cid if rewrite == "none" else f"{rewrite}|{cid}"
        h = hashlib.sha256(f"{self.replay_seed}|{s.job_id}|{n}|{variant}".encode()).hexdigest()
        return recs[int(h, 16) % len(recs)]

    def outcome(self, *, job_id: str, session_id: Optional[str] = None) -> dict:
        """Episode result for the reward; final_* describe the LAST rerun, best_job_wall_s and fixable are taken
        within the memory budget."""
        s = self._session(job_id, session_id)
        last = s.reruns[-1][1] if s.reruns else None
        best = self.table.best_within_budget.get((s.job, s.memory_budget or GRID[MEMORY_KEY][-1]))
        start_cell = (s.job, _variant(s.start)[0], s.start["cell_id"])
        return {
            "job_id": s.job_id,
            "job": s.job,
            "task": self.table.start_task(s.start),
            "start_fault": _variant(s.start)[1],
            "reruns": len(s.reruns),
            "config_changes": s.config_changes,
            "rewrite_changes": s.rewrite_changes,
            "spark_seconds": round(s.spark_seconds, 3),
            "start_job_wall_s": s.start.get("job_wall_s"),
            "start_cell_job_wall_s": self.table.correct_cell_job_wall_s.get(start_cell),
            "final_status": last and last["status"],
            "final_correct": bool(
                last
                and last["status"] == "success"
                and last["output_checksum"] == self.table.reference_checksum.get(s.job)
            ),
            "final_job_wall_s": last and last.get("job_wall_s"),
            "final_config": dict(s.last_run_config) if last else None,
            "final_rewrite": s.last_run_rewrite if last else None,
            "best_job_wall_s": best,
            "memory_budget": s.memory_budget,
            "fixable": best is not None,
            "escalated": s.escalation is not None,
            "escalation_reason": s.escalation,
        }

    async def release(self, *, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def aclose(self) -> None:
        self._closed = True
        self._sessions.clear()


def _implicit_session_id(job_id: str) -> str:
    """Until Halo passes session_id: one id per active Halo trajectory, stored on it; else job_id."""
    try:
        from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment

        traj = NativeToolUseEnvironment.active_trajectory()
    except ImportError:
        traj = None
    return job_id if traj is None else traj.info.setdefault("spark_session_id", uuid4().hex)


def live_runner(*, timeout_s: int = 300, max_concurrency: int = 1, host: str = "live") -> Callable:
    """Live backend: runner.run_one in a worker thread (fresh local-cluster per run, never a fault). Needs
    Java 17/21, pyspark, ~4 GB RAM per concurrent run; 8-50 s per run. Not reproducible run to run."""
    sem: Optional[asyncio.Semaphore] = None

    async def run(job: str, config: dict[str, str], rewrite: str, n: int, seed: int, scale: float) -> dict:
        nonlocal sem
        from . import runner

        sem = sem or asyncio.Semaphore(max_concurrency)  # created on the loop that uses it
        async with sem:
            rec = await asyncio.to_thread(
                runner.run_one,
                job,
                config,
                run_idx=n,
                seed=seed,
                scale=scale,
                timeout_s=timeout_s,
                host=host,
                rewrite=rewrite,
            )
        if rec["status"] == "infra_error":
            raise SparkReplayMiss("The Spark service could not start the job.")
        return rec

    return run


_TABLES: dict[tuple, ReplayTable] = {}


def client_factory(
    replay_paths, plans_path: Optional[str] = None, skew_path: Optional[str] = None, **client_kwargs
) -> Callable[[], ReplaySparkToolsClient]:
    """`client_factory` for SparkPilotEnvironment; the table loads once per process."""
    key = (tuple([replay_paths] if isinstance(replay_paths, str) else replay_paths), plans_path, skew_path)

    def build() -> ReplaySparkToolsClient:
        if key not in _TABLES:
            _TABLES[key] = ReplayTable.from_files(list(key[0]), plans_path, skew_path)
        return ReplaySparkToolsClient(_TABLES[key], **client_kwargs)

    return build


# --------------------------------------------------------------------------- Halo registration
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
REPLAY_PATHS = tuple(
    os.path.join(DATA_DIR, f"{name}.jsonl.gz")
    for name in ("replay", "replay_rewrites", "replay_faults", "replay_benchmarks")
)
PLANS_PATH = os.path.join(DATA_DIR, "plans.jsonl.gz")
SKEW_PATH = os.path.join(DATA_DIR, "skew.jsonl")
TRAIN_PATH = os.path.join(DATA_DIR, "sparkpilot_train.jsonl")
EVAL_PATH = os.path.join(DATA_DIR, "sparkpilot_train.eval.jsonl")


def build_environment(
    *,
    replay_paths=REPLAY_PATHS,
    plans_path: Optional[str] = PLANS_PATH,
    skew_path: Optional[str] = SKEW_PATH,
    backend: str = "replay",
    replay_seed: int = 0,
    max_reruns: Optional[int] = 8,
    max_spark_seconds: Optional[float] = None,
    **env_config,
):
    """SparkPilotEnvironment on the packaged replay table; the client arguments can be overridden from the
    training config's environment_kwargs, everything else goes to the environment."""
    from halo.environments.tasks.sparkpilot import SparkPilotEnvironment

    factory = client_factory(
        replay_paths,
        plans_path,
        skew_path,
        backend=backend,
        replay_seed=replay_seed,
        max_reruns=max_reruns,
        max_spark_seconds=max_spark_seconds,
    )
    return SparkPilotEnvironment(
        client_factory=factory,
        config_options=halo_config_options(),
        rewrite_options=halo_rewrite_options(),
        **env_config,
    )
