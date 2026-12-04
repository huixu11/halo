"""The fixed environment of a recorded Spark run: a configuration's values win over the defaults, a parameter it
leaves out takes a value of the grid, and the master sizes one executor by the configuration's cores and memory."""

from pathlib import Path

import pytest

from scripts.environments.spark_recovery.action_space import (
    CORES_PARAMETER,
    MEMORY_PARAMETER,
    build_action_space,
)
from scripts.environments.spark_recovery.run_environment import (
    FIXED_SPARK_SETTINGS,
    PARAMETER_DEFAULTS,
    resolve_master,
    resolve_spark_settings,
)


def test_a_configuration_wins_over_the_defaults_and_the_fixed_settings_hold():
    configuration = {MEMORY_PARAMETER: "512m", "spark.sql.shuffle.partitions": "4"}
    settings = resolve_spark_settings(configuration, Path("events"), Path("local"))
    assert settings[MEMORY_PARAMETER] == "512m"
    assert settings["spark.sql.shuffle.partitions"] == "4"
    assert settings["spark.sql.autoBroadcastJoinThreshold"] == "10m", "a parameter left out takes its default"
    assert settings["spark.task.maxFailures"] == "2"
    assert settings["spark.eventLog.compress"] == "false", "the recorder reads the event log as plain text"
    assert (settings["spark.eventLog.dir"], settings["spark.local.dir"]) == ("events", "local")
    assert resolve_master(settings) == "local-cluster[1,4,512]"


def test_the_master_takes_the_configurations_cores_and_memory_in_mib():
    configuration = {MEMORY_PARAMETER: "2g", CORES_PARAMETER: "1"}
    assert resolve_master(resolve_spark_settings(configuration, Path("e"), Path("l"))) == "local-cluster[1,1,2048]"


def test_every_parameter_but_the_memory_has_a_default_on_its_grid():
    space = build_action_space(with_candidates=True)
    assert set(PARAMETER_DEFAULTS) == set(space.parameters) - {MEMORY_PARAMETER}
    assert all(value in space.parameters[name] for name, value in PARAMETER_DEFAULTS.items())
    assert not set(FIXED_SPARK_SETTINGS) & set(space.parameters), "a fixed setting would hide a configuration's value"


@pytest.mark.parametrize(
    ("configuration", "problem"),
    [
        ({"spark.sql.shuffle.partitions": "4"}, "lacks spark.executor.memory"),
        ({MEMORY_PARAMETER: "1g", "spark.driver.memory": "8g"}, r"names \['spark.driver.memory'\], which are no"),
    ],
    ids=["no-memory", "a-fixed-setting"],
)
def test_a_configuration_without_its_memory_or_naming_a_fixed_setting_is_refused(configuration, problem):
    with pytest.raises(ValueError, match=problem):
        resolve_spark_settings(configuration, Path("events"), Path("local"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
