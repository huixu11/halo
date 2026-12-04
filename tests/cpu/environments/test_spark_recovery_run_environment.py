"""The fixed environment of a recorded Spark run: a configuration's values win over the defaults, a parameter it
leaves out takes a value of the grid, or 4 for the executor cores the grid leaves out, and the master sizes one
executor by the run's cores and memory."""

from pathlib import Path

import pytest

from scripts.environments.spark_recovery.action_space import (
    ACTION_SPACE,
    BROADCAST_PARAMETER,
    MEMORY_PARAMETER,
    PARTITIONS_PARAMETER,
)
from scripts.environments.spark_recovery.run_environment import (
    CORES_PARAMETER,
    FIXED_SPARK_SETTINGS,
    PARAMETER_DEFAULTS,
    resolve_master,
    resolve_spark_settings,
)


def test_a_configuration_wins_over_the_defaults_and_the_fixed_settings_hold():
    configuration = {MEMORY_PARAMETER: "512m", PARTITIONS_PARAMETER: "4"}
    settings = resolve_spark_settings(configuration, Path("events"), Path("local"))
    assert settings[MEMORY_PARAMETER] == "512m"
    assert settings[PARTITIONS_PARAMETER] == "4"
    assert settings[BROADCAST_PARAMETER] == "10m", "a parameter left out takes its default"
    assert settings["spark.task.maxFailures"] == "2"
    assert settings["spark.eventLog.compress"] == "false", "the recorder reads the event log as plain text"
    assert (settings["spark.eventLog.dir"], settings["spark.local.dir"]) == ("events", "local")
    assert resolve_master(settings) == "local-cluster[1,4,512]"


def test_the_master_takes_the_configurations_cores_and_memory_in_mib():
    configuration = {MEMORY_PARAMETER: "2g", CORES_PARAMETER: "1"}
    assert resolve_master(resolve_spark_settings(configuration, Path("e"), Path("l"))) == "local-cluster[1,1,2048]"


def test_every_grid_parameter_but_the_memory_has_a_default_on_the_grid_and_so_do_the_executor_cores():
    grid = set(ACTION_SPACE.parameters) - {MEMORY_PARAMETER}
    assert set(PARAMETER_DEFAULTS) == grid | {CORES_PARAMETER}
    assert all(PARAMETER_DEFAULTS[name] in ACTION_SPACE.parameters[name] for name in grid)
    named = {MEMORY_PARAMETER, *PARAMETER_DEFAULTS}
    assert not set(FIXED_SPARK_SETTINGS) & named, "a fixed setting would hide a configuration's value"


@pytest.mark.parametrize(
    ("configuration", "problem"),
    [
        ({PARTITIONS_PARAMETER: "4"}, "lacks spark.executor.memory"),
        ({MEMORY_PARAMETER: "1g", "spark.driver.memory": "8g"}, r"\['spark.driver.memory'\], which no run varies"),
    ],
    ids=["no-memory", "a-fixed-setting"],
)
def test_a_configuration_without_its_memory_or_naming_a_fixed_setting_is_refused(configuration, problem):
    with pytest.raises(ValueError, match=problem):
        resolve_spark_settings(configuration, Path("events"), Path("local"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
