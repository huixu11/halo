"""The Spark recovery scenarios: each runs a template the job script builds with exactly the parameters its builder
reads, the scenarios recorded first keep their ids, templates and parameters, the description a model reads names no
size and no cause of failure, and only the job script imports PySpark. The job script is read as source, never
imported."""

import ast
import re

import pytest

from scripts.environments.spark_recovery.job_process import JOB_SCRIPT
from scripts.environments.spark_recovery.scenarios import JOB_DESCRIPTIONS, build_scenarios
from tests.cpu.environments.spark_recovery_sources import imported_modules

# Words that would tell a model how much data a job reads or what makes it fail.
HINTS = re.compile(
    r"\b(?:skew\w*|hot|heavy|memory|heap|broadcast\w*|size\w*|small|large|big|huge|wide|million\w*|billion\w*|"
    r"spill\w*|partition\w*|executor\w*|oom)\b",
    re.IGNORECASE,
)
# The first scenarios a replay table was recorded from, in recording order, each with its template and parameters:
# a change to one would leave recorded runs describing a job the scenario no longer runs.
RECORDED_SCENARIOS = {
    "skewed_aggregation-hot-customer": (
        "skewed_aggregation",
        {
            "rows": 12_000_000,
            "partitions": 16,
            "customers": 200_000,
            "hot_customer_permille": 600,
            "amount_values": 3_000_000,
        },
    ),
    "driver_result-wide-collect": (
        "driver_result",
        {"rows": 2_000_000, "partitions": 16, "tokens": 2, "hash_rounds": 48},
    ),
    "broadcast_join-wide-products": (
        "broadcast_join",
        {
            "products": 1_200_000,
            "product_partitions": 32,
            "description_chars": 1000,
            "regions": 10,
            "sales": 5_000_000,
            "sale_partitions": 16,
        },
    ),
    "skewed_aggregation-many-customers": (
        "skewed_aggregation",
        {
            "rows": 6_000_000,
            "partitions": 16,
            "customers": 12_000_000,
            "hot_customer_permille": 10,
            "amount_values": 3_000_000,
        },
    ),
    "driver_result-over-limit": (
        "driver_result",
        {"rows": 6_000_000, "partitions": 96, "tokens": 4, "hash_rounds": 2},
    ),
    "range_join-price-bands": (
        "range_join",
        {
            "sales": 7_000_000,
            "sale_partitions": 16,
            "price_list": 1_000_000,
            "price_list_partitions": 8,
            "bands": 600,
            "band_width": 100,
        },
    ),
    "shuffled_hash_join-regional-customers": (
        "shuffled_hash_join",
        {
            "customers": 360_000,
            "customer_partitions": 16,
            "record_chars": 2000,
            "segments": 500,
            "sales": 12_000_000,
            "sale_partitions": 16,
        },
    ),
    "shuffled_hash_join-national-customers": (
        "shuffled_hash_join",
        {
            "customers": 1_800_000,
            "customer_partitions": 32,
            "record_chars": 2000,
            "segments": 500,
            "sales": 12_000_000,
            "sale_partitions": 16,
        },
    ),
}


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


def test_the_recorded_scenarios_lead_the_recording_order_unchanged():
    recorded = build_scenarios()[: len(RECORDED_SCENARIOS)]
    assert [scenario.scenario_id for scenario in recorded] == list(RECORDED_SCENARIOS)
    for scenario in recorded:
        assert (scenario.job, scenario.parameters) == RECORDED_SCENARIOS[scenario.scenario_id], scenario.scenario_id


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
