"""Build the SparkPilot GRPO dataset from the replay table: one row per failed starting run.

  python sparkpilot_dataset.py --replay results/replay.jsonl --out results/sparkpilot_train.jsonl

Row: {"prompt": str, "spark_job_id": "<record_id>|budget:<memory>", "job": str, "task": str, "start_cell_id": str,
"fault": str, "memory_budget": str}. Only `prompt` and `spark_job_id` matter to Halo (put spark_job_id in context_fields).

Each start gets one executor-memory budget, drawn by its record_id from the grid values at or above its starting
memory, so some starts (agg_skew at 512m) have no fix within budget and the right action is escalate.

Starts are runs of the original code. Task "failure" (failed or timed out):
  - config failures: runs in a cell that fails in the majority of its repeats (a cell that usually
    succeeds would let a plain rerun "fix" the job by luck; --include-flaky keeps those too);
  - fault failures: runs with an injected fault (grid.FAULTS) in a cell that succeeds in the majority of
    its clean repeats, so the fault caused the failure and a plain rerun is the right fix.
Task "slow": runs of a cell correct in every repeat whose median time is at least SLOW_FACTOR times the best
time within the start's budget, so the gap stands well clear of run-to-run noise.
"""

import argparse
import hashlib
import json
import os
import random
import sys

from .client import MEMORY_KEY, ReplayTable, scenario_id
from .grid import GRID

PROMPT = (
    "The Spark job `{job}` failed. Find out why and fix it: use get_summary, show_plan and inspect_skew to "
    "inspect it, set_config to change settings, apply_rewrite to switch to one of the job's listed code "
    "rewrites, and rerun to try again. The data cannot change, and the job must still produce its correct "
    "result. Keep spark.executor.memory within the job's memory budget, which get_summary shows. Aim for a run "
    "that succeeds and is fast, with as few reruns as you need. When the last rerun succeeds, reply with a short "
    "explanation of the cause and your fix. If no change within the budget can make the job produce its correct "
    "result, call escalate with the reason instead."
)
SLOW_PROMPT = (
    "The Spark job `{job}` succeeds but is slow. Find out why and make it faster: use get_summary, show_plan and "
    "inspect_skew to inspect it, set_config to change settings, apply_rewrite to switch to one of the job's listed "
    "code rewrites, and rerun to try again. The data cannot change, and the job must still produce its correct "
    "result. Keep spark.executor.memory within the job's memory budget, which get_summary shows. Aim for the "
    "fastest run you can reach, with as few reruns as you need. When the last rerun is fast, reply with a short "
    "explanation of the cause and your fix."
)
PROMPTS = {"failure": PROMPT, "slow": SLOW_PROMPT}
SLOW_FACTOR = 1.5


def memory_budget(record: dict) -> str:
    """The start's budget: a grid memory at or above its starting memory, drawn by its record_id."""
    options = GRID[MEMORY_KEY][GRID[MEMORY_KEY].index(record["config"][MEMORY_KEY]) :]
    return options[int(hashlib.sha256(record["record_id"].encode()).hexdigest(), 16) % len(options)]


FAILED = ("failure", "timeout")


def build_rows(table, include_flaky=False):
    rows = []

    def add(r, budget=None):
        budget = budget or memory_budget(r)
        task = table.start_task(r)
        rows.append(
            {
                "prompt": PROMPTS[task].format(job=r["job"]),
                "spark_job_id": scenario_id(r["record_id"], budget),
                "job": r["job"],
                "task": task,
                "start_cell_id": r["cell_id"],
                "fault": r.get("fault") or "none",
                "memory_budget": budget,
            }
        )

    for (_job, rewrite, _cid), recs in sorted(table.by_cell.items()):
        failed = [r for r in recs if r["status"] in FAILED]
        if rewrite == "none" and failed and (include_flaky or len(failed) * 2 > len(recs)):
            for r in failed:
                add(r)
    for _rid, r in sorted(table.by_record.items()):
        clean = table.by_cell.get((r["job"], "none", r["cell_id"]), [])
        if (
            (r.get("fault") or "none") != "none"
            and r["status"] in FAILED
            and sum(c["status"] == "success" for c in clean) * 2 > len(clean)
        ):
            add(r)
    for (job, rewrite, cid), recs in sorted(table.by_cell.items()):
        median = table.correct_cell_job_wall_s.get((job, rewrite, cid))
        if rewrite != "none" or median is None or any(table.start_task(r) != "slow" for r in recs):
            continue
        budget = memory_budget(recs[0])
        if median >= SLOW_FACTOR * table.best_within_budget[(job, budget)]:
            for r in recs:
                add(r, budget)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-flaky", action="store_true")
    ap.add_argument(
        "--eval-frac",
        type=float,
        default=0.0,
        help="hold out this fraction of start CELLS (all their runs) into <out>.eval.jsonl",
    )
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = build_rows(ReplayTable.from_files(a.replay), a.include_flaky)
    held = set()
    for task in PROMPTS:  # each task's cells are held out on their own, so adding a task moves no other split
        cells = sorted({(r["job"], r["start_cell_id"]) for r in rows if r["task"] == task})
        random.Random(a.seed).shuffle(cells)
        held |= {(task, *c) for c in cells[: int(len(cells) * a.eval_frac)]}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    splits = {a.out: [r for r in rows if (r["task"], r["job"], r["start_cell_id"]) not in held]}
    if held:
        splits[os.path.splitext(a.out)[0] + ".eval.jsonl"] = [
            r for r in rows if (r["task"], r["job"], r["start_cell_id"]) in held
        ]
    for path, rs in splits.items():
        with open(path, "w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{len(rs)} rows -> {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
