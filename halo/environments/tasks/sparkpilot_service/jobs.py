"""PySpark jobs. JOBS[job](spark, seed, scale, rewrite) -> dict(output_rows, output_checksum).

All data is generated deterministically from spark.range + xxhash64(seed), so the same seed gives the
same output checksum no matter which config / partitioning was used. Checksums are order-independent
(sum of row hashes mod a prime). `rewrite` picks a variant from grid.REWRITES ("none" = original);
the rewrites described as "Same result" give the original checksum.
"""

from pyspark.sql import functions as F

P = 2147483647  # 2^31-1, keeps sums far from long overflow (ANSI mode is on)
SALTS = 16


def _h(seed, *cols):
    return F.xxhash64(F.lit(seed), *cols)


def _checksum_query(df, cols):
    """count + order-independent checksum of the given columns (one row, not yet executed)."""
    return df.select(
        F.count(F.lit(1)).alias("n"),
        F.sum(F.pmod(F.xxhash64(*cols), F.lit(P))).alias("cs"),
    )


def _checksum_result(query):
    """One action: run the checksum query."""
    row = query.collect()[0]
    return {"output_rows": int(row["n"]), "output_checksum": str(int(row["cs"] or 0) % P)}


# ---------------------------------------------------------------------------
# 1) agg_skew: groupBy on a skewed key with collect_list -> one huge group buffer
#    -> executor OOM with small spark.executor.memory.
# ---------------------------------------------------------------------------
def _agg_skew_input(spark, seed, scale):
    n = int(4_000_000 * scale)
    u = F.pmod(_h(seed, F.col("id")), F.lit(1_000_000)) / F.lit(1_000_000.0)
    return spark.range(0, n, numPartitions=16).select(
        F.when(u < 0.5, F.lit(0))
        .otherwise(F.pmod(_h(seed + 1, F.col("id")), F.lit(10_000)) + 1)
        .alias("k"),  # 50% key 0
        F.concat(F.lit("v"), F.sha2(F.col("id").cast("string"), 256)).alias("v"),  # 65-char string
    )


def agg_skew_query(spark, seed=0, scale=1.0, rewrite="none"):
    """The DataFrame whose execution IS the job (also used by plans.py)."""
    df = _agg_skew_input(spark, seed, scale)
    if rewrite == "salt_keys":
        part = (
            df.withColumn("salt", F.pmod(F.xxhash64("v"), F.lit(SALTS)))
            .groupBy("k", "salt")
            .agg(F.collect_list("v").alias("p"))
        )
        out = part.groupBy("k").agg(F.sort_array(F.flatten(F.collect_list("p"))).alias("vs"))
    elif rewrite == "hash_values":
        out = df.groupBy("k").agg(F.sum(F.pmod(F.xxhash64("v"), F.lit(P))).alias("vs"))
    else:
        out = df.groupBy("k").agg(F.sort_array(F.collect_list("v")).alias("vs"))
    return _checksum_query(out, ["k", "vs"])


def agg_skew(spark, seed=0, scale=1.0, rewrite="none"):
    return _checksum_result(agg_skew_query(spark, seed, scale, rewrite))


# ---------------------------------------------------------------------------
# 2) collect_big: df.collect() of a ~150 MB result
#    -> fails when spark.driver.maxResultSize is too small (64m).
# ---------------------------------------------------------------------------
def collect_big_query(spark, seed=0, scale=1.0, rewrite="none"):
    df = spark.range(0, int(1_000_000 * scale), numPartitions=16).select(
        F.col("id"),
        F.concat(
            F.sha2(F.concat(F.lit(str(seed)), F.col("id").cast("string")), 256),
            F.sha2(F.col("id").cast("string"), 256),
        ).alias("s"),  # 128 chars, incompressible
    )
    if rewrite == "sample_rows":
        return df.sample(fraction=0.1, seed=seed)
    if rewrite == "checksum_on_executors":  # the driver loop below, as one aggregation
        return df.select(
            F.count(F.lit(1)).alias("n"),
            F.sum(F.col("id") * 131 + F.conv(F.substring("s", 1, 8), 16, 10).cast("long")).alias("cs"),
        )
    return df


def collect_big(spark, seed=0, scale=1.0, rewrite="none"):
    q = collect_big_query(spark, seed, scale, rewrite)
    if rewrite == "checksum_on_executors":
        row = q.collect()[0]
        return {"output_rows": int(row["n"]), "output_checksum": str(int(row["cs"] or 0) % P)}
    n = cs = 0
    for r in q.toLocalIterator() if rewrite == "local_iterator" else q.collect():
        n += 1
        cs = (cs + r["id"] * 131 + int(r["s"][:8], 16)) % P
    return {"output_rows": n, "output_checksum": str(cs)}


# ---------------------------------------------------------------------------
# 3) broadcast_join: fact x dim where dim is ~100 MB estimated / ~300 MB actual.
#    With autoBroadcastJoinThreshold=512m the planner broadcasts dim -> driver/executor
#    OOM; with -1 / 10m it falls back to sort-merge join and succeeds.
# ---------------------------------------------------------------------------
def _fact(spark, seed, scale):
    n_dim = int(2_000_000 * scale)
    return spark.range(0, int(10_000_000 * scale), numPartitions=16).select(
        F.pmod(_h(seed, F.col("id")), F.lit(n_dim)).alias("k"),
        F.col("id").alias("fid"),
    )


def broadcast_join_query(spark, seed=0, scale=1.0, rewrite="none"):
    fact = _fact(spark, seed, scale)
    dim = spark.range(0, int(2_000_000 * scale), numPartitions=8).select(
        F.col("id").alias("k"),
        F.sha2(F.concat(F.lit(str(seed)), F.col("id").cast("string")), 512).alias("a"),  # 128 chars
        F.sha2(F.col("id").cast("string"), 256).alias("b"),  # 64 chars
    )
    derived = [F.substring("a", 1, 8).alias("a8"), F.length("b").alias("lb")]
    if rewrite == "prune_dim_columns":
        out = fact.join(dim.select("k", *derived), "k").select("fid", "k", "a8", "lb")
    else:
        dim = {"merge_join_hint": dim.hint("merge"), "broadcast_hint": F.broadcast(dim)}.get(rewrite, dim)
        out = fact.join(dim, "k").select("fid", "k", *derived)
    return _checksum_query(out, ["fid", "k", "a8", "lb"])


def broadcast_join(spark, seed=0, scale=1.0, rewrite="none"):
    return _checksum_result(broadcast_join_query(spark, seed, scale, rewrite))


# ---------------------------------------------------------------------------
# 4) shuffle_agg: two aggregations over 8M events whose (k, c) pairs are almost all distinct, so the
#    partial aggregation barely shrinks the shuffle. 200 shuffle partitions -> many tiny tasks per stage;
#    4 -> a few huge tasks that spill at small executor memory. It succeeds either way, only slower.
# ---------------------------------------------------------------------------
def _events(spark, seed, scale):
    return spark.range(0, int(8_000_000 * scale), numPartitions=16).select(
        F.pmod(_h(seed, F.col("id")), F.lit(200_000)).alias("k"),
        F.pmod(_h(seed + 1, F.col("id")), F.lit(1_000)).alias("c"),
        F.pmod(_h(seed + 2, F.col("id")), F.lit(1_000)).alias("x"),
    )


def shuffle_agg_query(spark, seed=0, scale=1.0, rewrite="none"):
    ev = _events(spark, seed, scale)
    if rewrite == "prepartition_by_key":  # hash-partitioned by k satisfies both groupBys: one shuffle
        ev = ev.repartition(32, "k")
    per_kc = ev.groupBy("k", "c").agg(F.sum("x").alias("sx"), F.count(F.lit(1)).alias("n"))
    out = per_kc.groupBy("k").agg(F.sum("sx").alias("sx"), F.sum("n").alias("n"), F.max("sx").alias("mx"))
    return _checksum_query(out, ["k", "sx", "n", "mx"])


def shuffle_agg(spark, seed=0, scale=1.0, rewrite="none"):
    return _checksum_result(shuffle_agg_query(spark, seed, scale, rewrite))


# ---------------------------------------------------------------------------
# 5) small_dim_join: 6M-row fact table x 10k-row (~1 MB) dimension table. Under a broadcast threshold
#    of -1 the planner picks a sort-merge join and shuffles and sorts the whole fact table; a broadcast
#    join needs neither. It succeeds either way, only slower.
# ---------------------------------------------------------------------------
SMALL_DIM_ROWS = 10_000


def small_dim_join_fact(spark, seed, scale):
    return spark.range(0, int(6_000_000 * scale), numPartitions=16).select(
        F.col("id").alias("fid"),
        F.pmod(_h(seed, F.col("id")), F.lit(SMALL_DIM_ROWS)).alias("k"),
        F.sha2(F.col("id").cast("string"), 256).alias("p"),  # 64-char payload carried through the join
    )


def small_dim_join_query(spark, seed=0, scale=1.0, rewrite="none"):
    fact = small_dim_join_fact(spark, seed, scale)
    dim = spark.range(0, SMALL_DIM_ROWS, numPartitions=1).select(
        F.col("id").alias("k"),
        F.concat(F.lit("cat-"), F.col("id").cast("string")).alias("name"),
        F.pmod(_h(seed + 3, F.col("id")), F.lit(100)).alias("w"),
    )
    dim = {"merge_join_hint": dim.hint("merge"), "broadcast_hint": F.broadcast(dim)}.get(rewrite, dim)
    out = fact.join(dim, "k").select("fid", "k", "name", "w", F.substring("p", 1, 8).alias("p8"))
    return _checksum_query(out, ["fid", "k", "name", "w", "p8"])


def small_dim_join(spark, seed=0, scale=1.0, rewrite="none"):
    return _checksum_result(small_dim_join_query(spark, seed, scale, rewrite))


JOBS = {
    "agg_skew": agg_skew,
    "collect_big": collect_big,
    "broadcast_join": broadcast_join,
    "shuffle_agg": shuffle_agg,
    "small_dim_join": small_dim_join,
}

# The exact DataFrame each job executes, for explain() without running it (plans.py).
QUERIES = {
    "agg_skew": agg_skew_query,
    "collect_big": collect_big_query,
    "broadcast_join": broadcast_join_query,
    "shuffle_agg": shuffle_agg_query,
    "small_dim_join": small_dim_join_query,
}


def shuffle_keys(job, spark, seed=0, scale=1.0, rewrite="none"):
    """(rows carrying the key columns, key columns, what the key is) of the job's main shuffle, or None
    when the job has no shuffle. For inspect_skew (plans.py records the stats)."""
    if job == "agg_skew":
        df = _agg_skew_input(spark, seed, scale)
        if rewrite == "salt_keys":
            return (
                df.withColumn("salt", F.pmod(F.xxhash64("v"), F.lit(SALTS))),
                ["k", "salt"],
                "aggregation key (k, salt) of the first stage",
            )
        return df, ["k"], "aggregation key k"
    if job == "shuffle_agg":
        if rewrite == "prepartition_by_key":
            return _events(spark, seed, scale), ["k"], "repartition key k (both aggregations reuse it)"
        return _events(spark, seed, scale), ["k", "c"], "aggregation key (k, c) of the first aggregation"
    if job == "small_dim_join":
        return (
            small_dim_join_fact(spark, seed, scale),
            ["k"],
            "join key k on the fact table (shuffled only in a sort-merge join; a broadcast join does not "
            "shuffle the fact table); the dimension table has each k once",
        )
    if job == "broadcast_join":
        return (
            _fact(spark, seed, scale),
            ["k"],
            "join key k on the fact table (shuffled only in a sort-merge join; a broadcast join does not "
            "shuffle the fact table); the dimension table has each k once",
        )
    return None
