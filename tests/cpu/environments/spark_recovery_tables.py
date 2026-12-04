"""The small action space, scenarios and runs the Spark recovery tests build their replay tables from."""

from collections.abc import Mapping, Sequence

from scripts.environments.spark_recovery.action_space import MEMORY_PARAMETER, PARTITIONS_PARAMETER, ActionSpace
from scripts.environments.spark_recovery.replay_table import RunRecord, Scenario

PARTITIONS = PARTITIONS_PARAMETER
# Grid order: 512m/4, 512m/200, 1g/4, 1g/200, 2g/4, 2g/200.
SMALL_SPACE = ActionSpace({MEMORY_PARAMETER: ("512m", "1g", "2g"), PARTITIONS: ("4", "200")})


def config(memory: str, partitions: str) -> dict[str, str]:
    """A configuration of :data:`SMALL_SPACE`."""
    return {MEMORY_PARAMETER: memory, PARTITIONS: partitions}


def scenario(scenario_id: str, job: str = "join") -> Scenario:
    return Scenario(scenario_id, job, f"Job {scenario_id} joins the orders table with the customers table.", {})


def build_runs(scenario_id: str, cells: Mapping[tuple[str, str], Sequence[tuple[str, float]]]) -> list[RunRecord]:
    """One run per ``(status, elapsed_s)`` of each ``(memory, partitions)`` cell, its repeats numbered from 0, with no
    error and no metrics."""
    return [
        RunRecord(scenario_id, config(*cell), repeat, status, elapsed_s, None, None, {})
        for cell, outcomes in cells.items()
        for repeat, (status, elapsed_s) in enumerate(outcomes)
    ]
