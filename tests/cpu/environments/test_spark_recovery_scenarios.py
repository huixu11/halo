"""The Spark recovery scenarios: each runs a template the job script builds with exactly the parameters its builder
reads, the description a model reads names no size and no cause of failure, and only the job script imports
PySpark. The job script is read as source, never imported."""

import ast
import re

import pytest

from scripts.environments.spark_recovery.job_process import JOB_SCRIPT
from scripts.environments.spark_recovery.scenarios import JOB_DESCRIPTIONS, build_scenarios

# Words that would tell a model how much data a job reads or what makes it fail.
HINTS = re.compile(
    r"\b(?:skew\w*|hot|heavy|memory|heap|broadcast\w*|size\w*|small|large|big|huge|wide|million\w*|billion\w*|"
    r"spill\w*|partition\w*|executor\w*|oom)\b",
    re.IGNORECASE,
)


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


@pytest.mark.parametrize("job", sorted(JOB_DESCRIPTIONS))
def test_a_description_names_no_number_and_no_hint(job):
    description = JOB_DESCRIPTIONS[job]
    assert not re.search(r"\d", description), "a number would give the data's size away"
    assert not HINTS.findall(description)


def _imported(path) -> set[str]:
    """Every module ``path`` imports, and every name it imports from a module as ``module.name``."""
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.update({node.module, *(f"{node.module}.{alias.name}" for alias in node.names)})
    return modules


def test_only_the_job_script_imports_pyspark_and_nothing_imports_the_job_script():
    for path in sorted(JOB_SCRIPT.parent.glob("*.py")):
        modules = _imported(path)
        spark = sorted(module for module in modules if module.split(".")[0] in ("pyspark", "py4j"))
        assert bool(spark) == (path == JOB_SCRIPT), f"{path.name} imports {spark}"
        assert not [module for module in modules if module.split(".")[-1] == JOB_SCRIPT.stem], path.name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
