"""The Spark recovery scenarios: each runs a template the job script builds with exactly the parameters its builder
reads, the set is the one the replay table was recorded from, the description a model reads names no size and no cause
of failure, and only the job script imports PySpark. The job script is read as source, never imported."""

import ast
import hashlib
import json
import re
from collections.abc import Sequence

import pytest

from scripts.environments.spark_recovery.job_process import JOB_SCRIPT
from scripts.environments.spark_recovery.replay_table import Scenario
from scripts.environments.spark_recovery.scenarios import JOB_DESCRIPTIONS, build_scenarios
from tests.cpu.environments.spark_recovery_sources import imported_modules

# Words that would tell a model how much data a job reads or what makes it fail.
HINTS = re.compile(
    r"\b(?:skew\w*|hot|heavy|memory|heap|broadcast\w*|size\w*|small|large|big|huge|wide|million\w*|billion\w*|"
    r"spill\w*|partition\w*|executor\w*|oom)\b",
    re.IGNORECASE,
)
# The _scenario_set_digest of the scenarios the replay table was recorded from.
RECORDED_SCENARIOS_SHA256 = "c2362eb3bbeb87ba2cd46d78df44319d0d1814be6e6d9f13b66bf068ac8ef609"


def _scenario_set_digest(scenarios: Sequence[Scenario]) -> str:
    """The sha256 of the canonical JSON of ``scenarios``: their ids in order, each with its template, parameters and
    description."""
    document = [
        {
            "scenario_id": scenario.scenario_id,
            "job": scenario.job,
            "parameters": dict(scenario.parameters),
            "description": scenario.description,
        }
        for scenario in scenarios
    ]
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _builders() -> dict[str, ast.FunctionDef]:
    """Each template of the job script's JOB_BUILDERS, mapped to the definition of its builder."""
    tree = ast.parse(JOB_SCRIPT.read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign | ast.Assign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == "JOB_BUILDERS" for target in targets):
                return {
                    ast.literal_eval(key): functions[value.id]
                    for key, value in zip(node.value.keys, node.value.values, strict=True)
                }
    raise AssertionError("the job script defines no JOB_BUILDERS")


def _parameters_read(builder: ast.FunctionDef) -> set[str]:
    return {
        node.slice.value
        for node in ast.walk(builder)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "parameters"
        and isinstance(node.slice, ast.Constant)
    }


def test_every_template_has_a_builder_and_every_scenario_carries_what_its_builder_reads():
    builders = _builders()
    assert set(builders) == set(JOB_DESCRIPTIONS)
    scenarios = build_scenarios()
    assert len({scenario.scenario_id for scenario in scenarios}) == len(scenarios)
    assert {scenario.job for scenario in scenarios} == set(JOB_DESCRIPTIONS), "every template has a scenario"
    for scenario in scenarios:
        assert scenario.description == JOB_DESCRIPTIONS[scenario.job]
        assert set(scenario.parameters) == _parameters_read(builders[scenario.job]), scenario.scenario_id
        assert all(isinstance(value, int) and value > 0 for value in scenario.parameters.values())


def test_the_scenarios_are_the_set_the_replay_table_was_recorded_from():
    assert _scenario_set_digest(build_scenarios()) == RECORDED_SCENARIOS_SHA256, (
        "the scenarios differ from the set the replay table was recorded from: a change to one needs a new recording"
    )


@pytest.mark.parametrize("job", sorted(JOB_DESCRIPTIONS))
def test_a_description_names_no_number_and_no_hint(job):
    description = JOB_DESCRIPTIONS[job]
    assert not re.search(r"\d", description), "a number would give the data's size away"
    assert not HINTS.findall(description)


def test_only_the_job_script_imports_pyspark_and_nothing_imports_the_job_script():
    for path in sorted(JOB_SCRIPT.parent.glob("*.py")):
        modules = imported_modules(path)
        spark = sorted(module for module in modules if module.split(".")[0] in ("pyspark", "py4j"))
        assert bool(spark) == (path == JOB_SCRIPT), f"{path.name} imports {spark}"
        assert not [module for module in modules if module.split(".")[-1] == JOB_SCRIPT.stem], path.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
