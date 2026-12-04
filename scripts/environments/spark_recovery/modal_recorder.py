"""Records a replay table on Modal: each pending cell's job runs in a container held to CONTAINER_CPUS cores and
CONTAINER_MEMORY_MIB of memory, and its raw run lands in the local output directory as it ends, so a rerun resumes.
Usage, from the repository root: ``modal run -m scripts.environments.spark_recovery.modal_recorder --output-dir
<dir> [--action-space <json file>] [--with-candidates] [--scenarios <id,id>] [--repeats <n>]``."""

from __future__ import annotations

import argparse

import modal

from scripts.environments.spark_recovery.recorder import (
    Cell,
    RawRun,
    add_plan_arguments,
    execute_cell,
    parse_plan,
    pending_cells,
    read_raw_runs,
    record_outcomes,
    save_assembled_table,
)
from scripts.environments.spark_recovery.replay_table import Scenario
from scripts.environments.spark_recovery.run_environment import TIME_LIMIT_S

PYSPARK_VERSION = "4.3.0"
CONTAINER_CPUS = 4.0
CONTAINER_MEMORY_MIB = 8192
MAX_CONTAINERS = 32
# Beyond the job's own time limit: starting the job process, killing it, and returning its event log.
CONTAINER_OVERHEAD_S = 120

image = (
    # Debian 12, since Debian 13, which modal.Image.debian_slim tracks, packages no OpenJDK 17.
    modal.Image.from_registry("python:3.12-slim-bookworm")
    .apt_install("openjdk-17-jdk-headless")
    .uv_pip_install(f"pyspark=={PYSPARK_VERSION}")
    .add_local_python_source("scripts.environments.spark_recovery")
)
# The modules the image carries are all a container imports: the rest of scripts/ stays local.
app = modal.App("spark-recovery-recorder", image=image, include_source=False)


@app.function(
    cpu=(CONTAINER_CPUS, CONTAINER_CPUS),
    memory=(CONTAINER_MEMORY_MIB, CONTAINER_MEMORY_MIB),
    timeout=TIME_LIMIT_S + CONTAINER_OVERHEAD_S,
    max_containers=MAX_CONTAINERS,
)
def run_cell(cell: Cell, scenario: Scenario) -> tuple[RawRun, bytes | None]:
    """:func:`execute_cell` in a container of its own, where the job process gets every core and all the memory."""
    return execute_cell(cell, scenario)


@app.local_entrypoint()
def main(*arguments: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_arguments(parser)
    options, plan = parse_plan(parser, arguments)
    pending = pending_cells(plan, read_raw_runs(options.output_dir))
    print(f"{len(pending)} of the plan's {len(plan.cells())} cells to run", flush=True)
    outcomes = run_cell.starmap(
        [(cell, plan.require_scenario(cell.scenario_id)) for cell in pending],
        order_outputs=False,
        return_exceptions=True,
    )
    record_outcomes(options.output_dir, outcomes, len(pending))
    save_assembled_table(plan, options.output_dir)
