"""What a run can vary: the config grid (324 cells), the rewrite menu, the faults; stable ids.

No pyspark import: the SparkPilot client uses this module too.
"""

import hashlib
import itertools
import json

GRID = {
    "spark.executor.memory": ["512m", "1g", "2g"],
    "spark.sql.shuffle.partitions": ["4", "32", "200"],
    "spark.sql.adaptive.enabled": ["false", "true"],
    "spark.sql.autoBroadcastJoinThreshold": ["-1", "10m", "512m"],
    "spark.driver.maxResultSize": ["64m", "1g"],
    "spark.executor.cores": ["1", "2", "4"],
}

# Things that are NOT part of the grid but fixed for every run (recorded in each record).
# The master is local-cluster with arguments workers, cores_per_worker and mem_per_worker_mb.
# One worker with 4 cores / 4 GB: executor.cores=1 -> up to 4 executors, =4 -> 1 executor
# (memory permitting). Total executor heap is capped at 4 GB, so it fits an 8 GB container.
FIXED_CONF = {
    "spark.master": "local-cluster[1,4,4096]",
    "spark.driver.memory": "1g",
    "spark.cores.max": "4",
    "spark.task.maxFailures": "4",
    "spark.ui.enabled": "false",
    "spark.eventLog.enabled": "true",
    "spark.eventLog.compress": "false",
    "spark.eventLog.rolling.enabled": "false",
    "spark.eventLog.logStageExecutorMetrics": "true",
    "spark.sql.ansi.enabled": "true",
    # sample executor heap often enough that ~10s jobs still get peak-memory numbers
    "spark.executor.heartbeatInterval": "2s",
    "spark.executor.metrics.pollingInterval": "500ms",
}


def cell_id(config: dict) -> str:
    """Stable 10-char id for a config dict (order-independent)."""
    s = json.dumps({k: str(config[k]) for k in sorted(config)}, separators=(",", ":"))
    return hashlib.sha1(s.encode()).hexdigest()[:10]


# Fixed menu of code rewrites per job (jobs.py implements them). "none" = the original code.
# Some keep the result; some do not (the description says so) and fail the checksum check.
REWRITES = {
    "agg_skew": {
        "salt_keys": "Two-stage aggregation: split every key into 16 salt buckets, collect and merge a partial list "
        "per (key, bucket), then merge the partial lists of each key and sort. Same result.",
        "hash_values": "Replace each key's sorted value list by one hash of its values. Far less memory, but the "
        "output no longer contains the lists.",
    },
    "collect_big": {
        "local_iterator": "Fetch the rows to the driver one partition at a time (toLocalIterator) instead of one "
        "collect(). Same result.",
        "checksum_on_executors": "Compute the row count and checksum with Spark on the executors and send only "
        "those two numbers to the driver. Same result.",
        "sample_rows": "Collect a 10% random sample of the rows instead of all of them. The result covers only "
        "the sample.",
    },
    "broadcast_join": {
        "prune_dim_columns": "Compute the two derived dimension columns (first 8 chars of a, length of b) before "
        "the join, so the join carries 2 small columns instead of 2 long strings. Same result.",
        "merge_join_hint": "Hint a sort-merge join for the dimension table, whatever the broadcast threshold. "
        "Same result.",
        "broadcast_hint": "Hint a broadcast of the dimension table, whatever the broadcast threshold. Same result.",
    },
    "shuffle_agg": {
        "prepartition_by_key": "Repartition the events by k into 32 partitions once, so both aggregations "
        "reuse that partitioning instead of shuffling twice. Same result.",
    },
    "small_dim_join": {
        "broadcast_hint": "Hint a broadcast of the dimension table, whatever the broadcast threshold. Same result.",
        "merge_join_hint": "Hint a sort-merge join for the dimension table, whatever the broadcast threshold. "
        "Same result.",
    },
}

# Runtime faults the runner can inject into a run (faults.py). Only starting runs are recorded with one:
# a fault is transient, so reruns never have it.
FAULTS = ("kill_executors", "lose_shuffle_files")


def variants(job):
    """The job's code variants: "none" (original) first, then its rewrites."""
    return ("none", *REWRITES[job])


def record_id(job, cid, run_idx, rewrite="none", fault="none"):
    """Unique id of one run; the original code without fault keeps the short form "{job}|{cell_id}|r{i}"."""
    parts = [job, cid]
    if rewrite != "none":
        parts.append(f"rw:{rewrite}")
    if fault != "none":
        parts.append(f"fault:{fault}")
    return "|".join(parts + [f"r{run_idx}"])


def all_cells():
    keys = list(GRID)
    out = []
    for i, values in enumerate(itertools.product(*(GRID[k] for k in keys))):
        cfg = dict(zip(keys, values, strict=False))
        out.append({"cell_index": i, "cell_id": cell_id(cfg), "config": cfg})
    return out


if __name__ == "__main__":
    cells = all_cells()
    print(len(cells), "cells")
    print(json.dumps(cells[0], indent=2))
