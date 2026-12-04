"""The fixed environment of every recorded Spark run: the settings no configuration changes, the value a parameter takes
when a configuration leaves it out (each ACTION_SPACE parameter but the executor memory, which a configuration always
sets, and the executor cores), the cluster the job runs on, the job process's environment variables and its time
limit."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from scripts.environments.spark_recovery.action_space import (
    ADAPTIVE_PARAMETER,
    BROADCAST_PARAMETER,
    MEMORY_PARAMETER,
    PARTITIONS_PARAMETER,
    RESULT_LIMIT_PARAMETER,
    memory_bytes,
)

# The whole job process, JVM start and teardown included: a run still going then is recorded as a timeout.
TIME_LIMIT_S = 300
CORES_PARAMETER = "spark.executor.cores"
MASTER_TEMPLATE = "local-cluster[1,{cores},{memory_mib}]"
FIXED_SPARK_SETTINGS = {
    "spark.driver.memory": "2g",
    "spark.task.maxFailures": "2",
    "spark.stage.maxConsecutiveAttempts": "2",
    "spark.ui.enabled": "false",
    "spark.ui.showConsoleProgress": "false",
    # One plain file per run, which the recorder reads back whole.
    "spark.eventLog.enabled": "true",
    "spark.eventLog.compress": "false",
    "spark.eventLog.rolling.enabled": "false",
    # Samples executor heap use often enough for a task's end event to carry its peak.
    "spark.executor.metrics.pollingInterval": "250ms",
}
PARAMETER_DEFAULTS = {
    PARTITIONS_PARAMETER: "200",
    ADAPTIVE_PARAMETER: "true",
    BROADCAST_PARAMETER: "10m",
    RESULT_LIMIT_PARAMETER: "1g",
    # Off ACTION_SPACE's grid: its runs take 4 cores, and a grid read from a file may still name them.
    CORES_PARAMETER: "4",
}
# Binds the driver, the worker and the executors to loopback, whatever the machine's network.
PROCESS_ENVIRONMENT = {"SPARK_LOCAL_IP": "127.0.0.1"}
FIXED_ENVIRONMENT = {
    "master": MASTER_TEMPLATE.format(cores=f"<{CORES_PARAMETER}>", memory_mib=f"<{MEMORY_PARAMETER} in MiB>"),
    "spark_settings": FIXED_SPARK_SETTINGS,
    "parameter_defaults": PARAMETER_DEFAULTS,
    "process_environment": PROCESS_ENVIRONMENT,
    "time_limit_s": TIME_LIMIT_S,
}


def resolve_spark_settings(configuration: Mapping[str, str], event_log_dir: Path, local_dir: Path) -> dict[str, str]:
    """Every Spark setting of a run of ``configuration``: :data:`FIXED_SPARK_SETTINGS`, the configuration's values
    over :data:`PARAMETER_DEFAULTS`, and the run's event log and scratch directories. Raises when the configuration
    lacks the executor memory or names a parameter other than it and those of :data:`PARAMETER_DEFAULTS`."""
    if MEMORY_PARAMETER not in configuration:
        raise ValueError(f"the configuration lacks {MEMORY_PARAMETER}, which sizes the executor")
    if unknown := sorted(set(configuration) - {MEMORY_PARAMETER, *PARAMETER_DEFAULTS}):
        raise ValueError(
            f"the configuration names {unknown}, which no run varies: a run varies only {MEMORY_PARAMETER} and the "
            "parameters with a default in PARAMETER_DEFAULTS, while FIXED_SPARK_SETTINGS holds the settings every run "
            "shares"
        )
    return {
        **FIXED_SPARK_SETTINGS,
        **PARAMETER_DEFAULTS,
        **configuration,
        "spark.eventLog.dir": str(event_log_dir),
        "spark.local.dir": str(local_dir),
    }


def resolve_master(settings: Mapping[str, str]) -> str:
    """The master of a run with ``settings``: one worker holding one executor with the run's cores and memory."""
    memory_mib = memory_bytes(settings[MEMORY_PARAMETER]) // 2**20
    return MASTER_TEMPLATE.format(cores=int(settings[CORES_PARAMETER]), memory_mib=memory_mib)
