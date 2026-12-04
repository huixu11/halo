"""The Spark jobs of the job templates, and the process that runs one of them under one configuration and saves its
JobResult. The recorder starts it as ``python scripts/environments/spark_recovery/spark_jobs.py --job <template>
--parameters <json> --configuration <json> --output-dir <dir>``, one fresh process per run; nothing imports it.
Every job generates its data from ``spark.range`` with deterministic expressions, so each success of a scenario
collects the same rows."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from py4j.protocol import Py4JJavaError
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/environments/spark_recovery/spark_jobs.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.environments.spark_recovery.job_process import (  # noqa: E402
    EVENT_LOG_DIR,
    SPARK_LOCAL_DIR,
    JobResult,
    find_event_log,
    output_digest,
    parse_job_arguments,
    save_job_result,
)
from scripts.environments.spark_recovery.run_environment import resolve_master, resolve_spark_settings  # noqa: E402


def _hashed(column: str, salt: int, modulus: int) -> Column:
    """A deterministic pseudo-random number in [0, modulus) drawn from ``column`` and ``salt``."""
    return F.pmod(F.xxhash64(column, F.lit(salt)), F.lit(modulus))


def build_skewed_aggregation(spark: SparkSession, parameters: Mapping[str, int]) -> DataFrame:
    """Orders of which ``hot_customer_permille`` per mille belong to one customer, grouped per customer into the order
    count, the total and the median amount: the median holds every amount of a customer in one task's memory."""
    is_hot = _hashed("id", 1, 1000) < F.lit(parameters["hot_customer_permille"])
    orders = spark.range(0, parameters["rows"], 1, parameters["partitions"]).select(
        F.when(is_hot, F.lit(0)).otherwise(F.lit(1) + _hashed("id", 2, parameters["customers"])).alias("customer_id"),
        _hashed("id", 3, parameters["amount_values"]).alias("amount_cents"),
    )
    return orders.groupBy("customer_id").agg(
        F.count("*").alias("orders"),
        F.sum("amount_cents").alias("total_cents"),
        F.percentile("amount_cents", F.lit(0.5)).alias("median_cents"),
    )


def build_driver_result(spark: SparkSession, parameters: Mapping[str, int]) -> DataFrame:
    """Every account with ``tokens`` tokens, each ``hash_rounds`` rounds of SHA-256 over the account id: a result as
    wide as the accounts table, which the collect sends to the driver whole."""
    columns = [F.col("id").alias("account_id")]
    for index in range(parameters["tokens"]):
        token = F.sha2(F.concat_ws(":", F.col("id").cast("string"), F.lit(str(index))), 256)
        for _ in range(parameters["hash_rounds"] - 1):
            token = F.sha2(token, 256)
        columns.append(token.alias(f"token_{index}"))
    return spark.range(0, parameters["rows"], 1, parameters["partitions"]).select(*columns)


def build_broadcast_join(spark: SparkSession, parameters: Mapping[str, int]) -> DataFrame:
    """Sales joined to products whose seeded random description is ``description_chars`` long, while Spark estimates
    a computed string at 20 bytes: the products table looks small enough to broadcast and is not."""
    products = spark.range(0, parameters["products"], 1, parameters["product_partitions"]).select(
        F.col("id").alias("product_id"),
        F.concat(F.lit("region-"), F.pmod(F.col("id"), F.lit(parameters["regions"])).cast("string")).alias("region"),
        F.randstr(F.lit(parameters["description_chars"]), F.lit(7)).alias("description"),
    )
    sales = spark.range(0, parameters["sales"], 1, parameters["sale_partitions"]).select(
        _hashed("id", 4, parameters["products"]).alias("product_id"),
        _hashed("id", 5, 100_000).alias("amount_cents"),
    )
    return (
        sales.join(products, "product_id")
        .groupBy("region")
        .agg(
            F.count("*").alias("sales"),
            F.sum("amount_cents").alias("total_cents"),
            F.sum(F.length("description")).alias("description_chars"),
        )
    )


JOB_BUILDERS: dict[str, Callable[[SparkSession, Mapping[str, int]], DataFrame]] = {
    "skewed_aggregation": build_skewed_aggregation,
    "driver_result": build_driver_result,
    "broadcast_join": build_broadcast_join,
}


def _run_action(frame: DataFrame) -> JobResult:
    """Collect ``frame``, timing the action alone. A failure Spark reports becomes a failed result carrying the Java
    exception's class and stack trace; any other exception propagates, since it is no run of the job."""
    start = time.perf_counter()
    try:
        rows = frame.collect()
    except Py4JJavaError as error:
        return JobResult(
            status="failed",
            elapsed_s=round(time.perf_counter() - start, 3),
            digest=None,
            exception_class=error.java_exception.getClass().getName(),
            exception_text=str(error).removeprefix(f"{error.errmsg}: "),
            event_log=None,
        )
    elapsed_s = round(time.perf_counter() - start, 3)
    return JobResult("success", elapsed_s, output_digest(rows), None, None, None)


def main(argv: Sequence[str] | None = None) -> None:
    arguments = parse_job_arguments(argv)
    output_dir = arguments.output_dir
    settings = resolve_spark_settings(
        arguments.configuration, output_dir / EVENT_LOG_DIR, output_dir / SPARK_LOCAL_DIR
    )
    (output_dir / EVENT_LOG_DIR).mkdir(parents=True, exist_ok=True)
    builder = SparkSession.builder.master(resolve_master(settings)).appName(arguments.job)
    spark = builder.config(map=settings).getOrCreate()
    result = _run_action(JOB_BUILDERS[arguments.job](spark, arguments.parameters))
    spark.stop()
    event_log = find_event_log(output_dir)
    relative = None if event_log is None else event_log.relative_to(output_dir).as_posix()
    save_job_result(replace(result, event_log=relative), output_dir)


if __name__ == "__main__":
    main()
