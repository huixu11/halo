"""Record what show_plan and inspect_skew serve: physical plans -> plans.jsonl, key-skew stats -> skew.jsonl.

Plans. Only three grid keys change the plan Spark picks before it runs anything:
  spark.sql.adaptive.enabled, spark.sql.autoBroadcastJoinThreshold, spark.sql.shuffle.partitions.
Memory, cores and maxResultSize change what happens at run time, not the plan. So every job variant
(original + rewrites) needs 18 explain() calls; nothing is executed. With AQE on, this is the
*initial* plan (`AdaptiveSparkPlan isFinalPlan=false`); AQE re-plans after shuffles at run time.

Skew. For each job variant with a shuffle: rows, distinct keys, the top keys, and how many rows hash to
each post-shuffle partition for every shuffle.partitions value (Spark's HashPartitioning:
pmod(murmur3(keys, 42), n), the same as F.hash). This runs small aggregations over the generated data.

  python plans.py --out results/plans.jsonl --skew-out results/skew.jsonl   # needs Java 17/21, ~2 min
"""

import argparse
import contextlib
import importlib
import io
import itertools
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if __package__:  # imported from Halo
    from .grid import FIXED_CONF, GRID, variants
else:  # run as a script
    sys.path.insert(0, HERE)
    from grid import FIXED_CONF, GRID, variants


def _local(name):
    return importlib.import_module(f".{name}", __package__) if __package__ else importlib.import_module(name)


PLAN_KEYS = (
    "spark.sql.adaptive.enabled",
    "spark.sql.autoBroadcastJoinThreshold",
    "spark.sql.shuffle.partitions",
)
MAX_PLAN_CHARS = 6000
TOP_KEYS = 5


def plan_key(job, config, rewrite="none"):
    """Lookup key shared with sparkpilot_client: the job variant plus the plan-relevant config values."""
    head = job if rewrite == "none" else f"{job}@{rewrite}"
    return head + "|" + "|".join(f"{k}={config[k]}" for k in PLAN_KEYS)


def _session():
    from pyspark.sql import SparkSession  # noqa: PLC0415 - pyspark is optional

    # local[2] is enough: the plan does not depend on the master, and the skew counts are small.
    b = SparkSession.builder.master("local[2]").appName("sparkpilot-plans")
    for k, v in FIXED_CONF.items():
        if k not in ("spark.master",) and not k.startswith("spark.eventLog"):
            b = b.config(k, v)
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _plans(spark, seed, scale):
    QUERIES = _local("jobs").QUERIES

    for job, build in QUERIES.items():
        for rewrite in variants(job):
            for values in itertools.product(*(GRID[k] for k in PLAN_KEYS)):
                cfg = dict(zip(PLAN_KEYS, values, strict=False))
                for k, v in cfg.items():
                    spark.conf.set(k, v)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):  # explain() prints through Python's print()
                    build(spark, seed=seed, scale=scale, rewrite=rewrite).explain(mode="formatted")
                yield {
                    "plan_key": plan_key(job, cfg, rewrite),
                    "job": job,
                    "rewrite": rewrite,
                    "config": cfg,
                    "seed": seed,
                    "scale": scale,
                    "spark_version": spark.version,
                    "plan": buf.getvalue().strip()[:MAX_PLAN_CHARS],
                }


def _skew(spark, seed, scale):
    from pyspark.sql import functions as F  # noqa: PLC0415 - pyspark is optional

    jobs = _local("jobs")
    QUERIES, shuffle_keys = jobs.QUERIES, jobs.shuffle_keys

    for job in QUERIES:
        for rewrite in variants(job):
            found = shuffle_keys(job, spark, seed, scale, rewrite)
            rec = {"job": job, "rewrite": rewrite, "seed": seed, "scale": scale}
            if found is None:
                yield {**rec, "key": None}
                continue
            df, keys, what = found
            counts = df.groupBy(*keys).count().cache()
            totals = counts.agg(F.sum("count").alias("rows"), F.count(F.lit(1)).alias("keys")).collect()[0]
            top = counts.orderBy(F.desc("count"), *keys).limit(TOP_KEYS).collect()
            parts = {}
            for n in sorted({int(v) for v in GRID["spark.sql.shuffle.partitions"]}):
                got = dict(
                    counts.groupBy(F.pmod(F.hash(*keys), F.lit(n)).alias("p"))
                    .agg(F.sum("count").alias("rows"))
                    .collect()
                )
                rows = [int(got.get(i, 0)) for i in range(n)]
                parts[str(n)] = {
                    "max": max(rows),
                    "median": statistics.median(rows),
                    "min": min(rows),
                    "empty": rows.count(0),
                }
            counts.unpersist()
            yield {
                **rec,
                "key": keys,
                "key_description": what,
                "rows": int(totals["rows"]),
                "distinct_keys": int(totals["keys"]),
                "top_keys": [{"key": {k: r[k] for k in keys}, "rows": int(r["count"])} for r in top],
                "rows_per_partition": parts,
            }


def record(out, skew_out, seed=0, scale=1.0):
    spark = _session()
    for path, rows in ((out, _plans(spark, seed, scale)), (skew_out, _skew(spark, seed, scale))):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        n = 0
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
        print(f"wrote {n} rows -> {path}", file=sys.stderr)
    spark.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/plans.jsonl")
    ap.add_argument("--skew-out", default="results/skew.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    record(a.out, a.skew_out, a.seed, a.scale)
