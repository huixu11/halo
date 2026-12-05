"""Spark session lifecycle, repeated job execution, and the shuffle benchmark."""

import hashlib
import json
from collections.abc import Callable, Mapping
from statistics import median
from time import perf_counter
from typing import Any

SessionFactory = Callable[[str, str, Mapping[str, str]], Any]
SparkJob = Callable[[Any], Any]


class SparkRunner:
    """Owns a SparkSession and measures jobs against its live configuration."""

    def __init__(
        self,
        *,
        master: str = "local[2]",
        app_name: str = "SparkAgentBenchmark",
        spark_conf: Mapping[str, str] | None = None,
        session_factory: SessionFactory | None = None,
    ) -> None:
        """Configure a runner, optionally with a session factory for tests."""
        self.master = master
        self.app_name = app_name
        self.spark_conf = dict(spark_conf or {})
        self.spark: Any | None = None
        self._session_factory = session_factory

    def start(self) -> None:
        """Start the SparkSession; raise if this runner is already started."""
        if self.spark is not None:
            raise RuntimeError("SparkRunner is already started")
        self.spark = self._build_spark_session()

    def stop(self) -> None:
        """Stop the owned SparkSession if it is running."""
        if self.spark is None:
            return
        self.spark.stop()
        self.spark = None

    def require_spark(self) -> Any:
        """Return the running SparkSession or raise if the runner has not started."""
        if self.spark is None:
            raise RuntimeError("Start SparkRunner before accessing the SparkSession")
        return self.spark

    def run_job(
        self,
        name: str,
        job: SparkJob,
        *,
        config: Mapping[str, str] | None = None,
        warmups: int = 0,
        repeats: int = 1,
    ) -> dict[str, Any]:
        """Run warmups and timed repetitions, returning their config, timings, and final result."""
        spark = self.require_spark()
        if warmups < 0:
            raise ValueError(f"warmups must be non-negative, got {warmups}")
        if repeats < 1:
            raise ValueError(f"repeats must be positive, got {repeats}")

        job_config = {key: str(value) for key, value in (config or {}).items()}
        for key, value in job_config.items():
            spark.conf.set(key, value)

        for _ in range(warmups):
            job(spark)

        samples_seconds = []
        result = None
        for _ in range(repeats):
            started_at = perf_counter()
            result = job(spark)
            samples_seconds.append(perf_counter() - started_at)

        return {
            "name": name,
            "config": {
                "spark.master": self.master,
                "spark.app.name": self.app_name,
                **self.spark_conf,
                **job_config,
            },
            "warmups": warmups,
            "samples_seconds": samples_seconds,
            "median_runtime_seconds": median(samples_seconds),
            "result": result,
        }

    def __enter__(self) -> "SparkRunner":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def _build_spark_session(self) -> Any:
        """Build a SparkSession using the configured master and Spark settings."""
        if self._session_factory is not None:
            return self._session_factory(self.master, self.app_name, self.spark_conf)

        from pyspark.sql import SparkSession  # noqa: PLC0415

        builder = SparkSession.builder.master(self.master).appName(self.app_name)
        for key, value in self.spark_conf.items():
            builder = builder.config(key, value)
        return builder.getOrCreate()


def run_shuffle_partitions_benchmark(
    runner: SparkRunner,
    *,
    rows: int = 5_000_000,
    group_count: int = 100_000,
    baseline_partitions: int = 200,
    optimized_partitions: int = 8,
    repeats: int = 5,
) -> dict[str, Any]:
    """Return timing medians and exact result checks for partition counts on cached deterministic input."""
    if rows < 1:
        raise ValueError(f"rows must be positive, got {rows}")
    if not 1 <= group_count <= rows:
        raise ValueError(f"group_count must be between 1 and rows, got {group_count}")
    if baseline_partitions < 1 or optimized_partitions < 1:
        raise ValueError("shuffle partition counts must be positive")
    if baseline_partitions == optimized_partitions:
        raise ValueError("baseline and optimized shuffle partition counts must differ")
    if repeats < 3:
        raise ValueError(f"repeats must be at least 3, got {repeats}")
    spark = runner.require_spark()

    dataset = (
        spark.range(0, rows)
        .selectExpr(
            f"CAST(id % {group_count} AS INT) AS bucket",
            "CAST(id AS BIGINT) AS value",
        )
        .cache()
    )

    try:
        dataset.count()

        def aggregate(_: Any) -> list[Any]:
            return dataset.groupBy("bucket").sum("value").collect()

        settings = {
            "baseline": baseline_partitions,
            "optimized": optimized_partitions,
        }

        def measure(label: str, *, warmups: int = 0) -> dict[str, Any]:
            run = runner.run_job(
                "shuffle_partitions",
                aggregate,
                config={"spark.sql.shuffle.partitions": str(settings[label])},
                warmups=warmups,
            )
            run["result"] = [[int(row[0]), int(row[1])] for row in sorted(run["result"], key=lambda row: row[0])]
            return run

        runs: dict[str, list[dict[str, Any]]] = {"baseline": [], "optimized": []}

        for label in ("baseline", "optimized"):
            runs[label].append(measure(label, warmups=1))

        for sample_index in range(1, repeats):
            order = ("optimized", "baseline") if sample_index % 2 else ("baseline", "optimized")
            for label in order:
                runs[label].append(measure(label))

        baseline_result = runs["baseline"][0]["result"]
        optimized_result = runs["optimized"][0]["result"]
        results_repeat_consistently = all(run["result"] == baseline_result for run in runs["baseline"]) and all(
            run["result"] == optimized_result for run in runs["optimized"]
        )
        correctness = results_repeat_consistently and baseline_result == optimized_result

        def summarize(label: str) -> dict[str, Any]:
            side_runs = runs[label]
            samples_seconds = [run["samples_seconds"][0] for run in side_runs]
            result = side_runs[0]["result"]
            result_bytes = json.dumps(result, separators=(",", ":")).encode("utf-8")
            return {
                "shuffle_partitions": settings[label],
                "runtime_seconds": median(samples_seconds),
                "samples_seconds": samples_seconds,
                "config": side_runs[0]["config"],
                "result": {
                    "group_count": len(result),
                    "value_sum": sum(row[1] for row in result),
                    "sha256": hashlib.sha256(result_bytes).hexdigest(),
                },
            }

        baseline = summarize("baseline")
        optimized = summarize("optimized")
        return {
            "benchmark": "shuffle_partitions",
            "dataset": {
                "generator": "spark.range",
                "rows": rows,
                "group_count": group_count,
                "cached_before_measurement": True,
            },
            "baseline": baseline,
            "optimized": optimized,
            "correctness": correctness,
            "optimization_success": correctness and optimized["runtime_seconds"] < baseline["runtime_seconds"],
        }
    finally:
        dataset.unpersist()
