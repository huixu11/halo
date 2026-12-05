import json
import platform
import subprocess
import sys

import modal

from spark_runner import SparkRunner, run_shuffle_partitions_benchmark

image = (
    modal.Image.from_registry(
        "python:3.11-slim-bookworm",
        add_python="3.11",
    )
    .apt_install(
        "openjdk-17-jre-headless",
        "procps",
    )
    .env(
        {
            "JAVA_HOME": "/usr/lib/jvm/java-17-openjdk-amd64",
        }
    )
    .pip_install("pyspark==3.5.3")
    .add_local_python_source("spark_runner")
)

app = modal.App("spark-agent-environment")


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
)
def shuffle_partitions_benchmark(
    rows: int = 5_000_000,
    group_count: int = 100_000,
    repeats: int = 5,
) -> dict:
    java = subprocess.run(["java", "-version"], check=True, capture_output=True, text=True)
    java_version = (java.stderr or java.stdout).splitlines()[0]

    with SparkRunner(
        master="local[2]",
        app_name="ModalShufflePartitionsBenchmark",
        spark_conf={
            "spark.driver.memory": "2g",
            "spark.sql.shuffle.partitions": "200",
        },
    ) as runner:
        result = run_shuffle_partitions_benchmark(
            runner,
            rows=rows,
            group_count=group_count,
            repeats=repeats,
        )
        spark = runner.require_spark()
        result["environment"] = {
            "architecture": platform.machine(),
            "python": sys.version,
            "java": java_version,
            "spark": spark.version,
        }
        return result


@app.local_entrypoint()
def main(
    rows: int = 5_000_000,
    group_count: int = 100_000,
    repeats: int = 5,
) -> None:
    result = shuffle_partitions_benchmark.remote(
        rows=rows,
        group_count=group_count,
        repeats=repeats,
    )
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
