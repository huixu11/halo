import unittest
from unittest.mock import patch

import pytest

from spark_runner import SparkRunner


class _FakeSparkConfig:
    def __init__(self):
        self.values = {}

    def set(self, key, value):
        self.values[key] = value


class _FakeSparkSession:
    def __init__(self):
        self.conf = _FakeSparkConfig()
        self.stopped = False

    def stop(self):
        self.stopped = True


class SparkRunnerTests(unittest.TestCase):
    def test_runner_starts_stops_and_records_job_measurements(self):
        session = _FakeSparkSession()
        factory_calls = []
        runner = SparkRunner(
            master="local[2]",
            app_name="test-runner",
            spark_conf={"spark.driver.memory": "2g"},
            session_factory=lambda master, app_name, config: (
                factory_calls.append((master, app_name, config)) or session
            ),
        )
        job_calls = []

        with patch("spark_runner.perf_counter", side_effect=(1.0, 1.25, 2.0, 2.5)):
            with runner:
                result = runner.run_job(
                    "sum",
                    lambda spark: job_calls.append(spark) or 42,
                    config={"spark.sql.shuffle.partitions": "8"},
                    warmups=1,
                    repeats=2,
                )
                self.assertEqual(result["samples_seconds"], [0.25, 0.5])
                self.assertEqual(result["median_runtime_seconds"], 0.375)
                self.assertEqual(result["result"], 42)
                self.assertEqual(result["config"]["spark.master"], "local[2]")
                self.assertEqual(result["config"]["spark.driver.memory"], "2g")
                self.assertEqual(session.conf.values, {"spark.sql.shuffle.partitions": "8"})

        self.assertEqual(factory_calls, [("local[2]", "test-runner", {"spark.driver.memory": "2g"})])
        self.assertEqual(len(job_calls), 3)
        self.assertTrue(session.stopped)
        self.assertIsNone(runner.spark)

    def test_runner_rejects_invalid_measurement_counts(self):
        invalid_counts = (
            (-1, 1, "warmups must be non-negative"),
            (0, 0, "repeats must be positive"),
        )
        for warmups, repeats, message in invalid_counts:
            with self.subTest(warmups=warmups, repeats=repeats):
                runner = SparkRunner(session_factory=lambda *_: _FakeSparkSession())
                with runner:
                    with self.assertRaisesRegex(ValueError, message):
                        runner.run_job("sum", lambda _: 1, warmups=warmups, repeats=repeats)

    def test_runner_refuses_jobs_before_start(self):
        runner = SparkRunner(session_factory=lambda *_: _FakeSparkSession())
        with self.assertRaisesRegex(RuntimeError, "Start SparkRunner"):
            runner.run_job("sum", lambda _: 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
