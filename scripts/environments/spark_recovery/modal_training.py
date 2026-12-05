"""Trains the Spark recovery policy on Modal: one H100 runs train.py on a replay table and a split, from a `git
archive` of one commit in the Hopper Halo image with the Hub cache Volume as HF_HOME, and the checkpoints Volume keeps
what the run writes under the run's name. Usage, from the repository root: ``modal run -m
scripts.environments.spark_recovery.modal_training [--table <dir>] --split <file> --run <name> --output_dir <dir>
[--stages sft,grpo] [--commit <ref>]`` writes the run's log and summary to the output directory."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterable
from pathlib import Path

import modal
import modal.exception

from scripts.environments.spark_recovery.published_table import TABLE_HELP, resolve_table_dir
from scripts.environments.spark_recovery.replay_table import RUNS_FILE, TABLE_FILE, load_replay_table
from scripts.environments.spark_recovery.repository import (
    WORKSPACE,
    build_snapshot,
    build_workspace_env,
    reject_output_dir,
    resolve_commit,
    unpack_snapshot,
)
from scripts.environments.spark_recovery.scenario_split import load_scenario_split
from scripts.environments.spark_recovery.training_run import (
    DEFAULT_STAGES,
    SUMMARY_FILE,
    build_train_command,
    parse_stages,
    validate_run_name,
)
from scripts.environments.spark_recovery.volumes import (
    CHECKPOINTS_MOUNT,
    CHECKPOINTS_VOLUME,
    HF_CACHE_MOUNT,
    HF_CACHE_VOLUME,
)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
GPU = "H100"
# The merges load a model in host memory: 8 GB of bf16 weights for a 4B model, and the merged copy they save.
CPU_CORES = 8.0
MEMORY_MIB = 32768
# train.py's limit on one H100, nearly twice the 2,956 s a run of both stages took: SFT on 3,700 rows for two epochs
# took 525 s and offline GRPO on as many rows of 8 candidates, with its KL reference forward per micro-batch, 2,339 s;
# the rest is the two merges and writing the data.
RUN_TIMEOUT_S = 90 * 60
# Beyond RUN_TIMEOUT_S: unpacking the commit and copying the run into the checkpoints Volume.
CONTAINER_OVERHEAD_S = 10 * 60
LOG_FILE = "train.log"
LOG_TAIL_LINES = 80

# Image Builder 2025.06 keeps Modal's runtime apart from each image's Python packages (human-docs/modal.md).
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

halo_image = (
    modal.Image.from_registry(HALO_IMAGE).entrypoint([]).add_local_python_source("scripts.environments.spark_recovery")
)
hf_cache = modal.Volume.from_name(HF_CACHE_VOLUME, create_if_missing=True, version=2)
checkpoints = modal.Volume.from_name(CHECKPOINTS_VOLUME, create_if_missing=True, version=2)
# A container imports only the package halo_image adds; Halo itself runs from the commit's snapshot.
app = modal.App("spark-recovery-training", include_source=False)


def _keep_lines(stream: Iterable[str], log: list[str]) -> None:
    """Prints each line of train.py's output as it comes, for the app's log stream, and keeps it in ``log``."""
    for line in stream:
        print(line, end="", flush=True)
        log.append(line.rstrip("\n"))


def _run_logged(command: list[str], cwd: Path, env: dict[str, str], log: list[str], timeout_s: int) -> None:
    """Runs ``command`` from ``cwd``, its output joining ``log``. Raises with the log's tail when it exits with an
    error or is still running ``timeout_s`` after it started."""
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    reader = threading.Thread(target=_keep_lines, args=(process.stdout, log), daemon=True)
    reader.start()
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        reader.join()
        raise RuntimeError(
            f"{shlex.join(command)} was still running after {timeout_s} s:\n" + "\n".join(log[-LOG_TAIL_LINES:])
        ) from None
    reader.join()
    if process.returncode != 0:
        raise RuntimeError(
            f"{shlex.join(command)} exited with {process.returncode}:\n" + "\n".join(log[-LOG_TAIL_LINES:])
        )


@app.function(
    image=halo_image,
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_MIB,
    volumes={HF_CACHE_MOUNT.as_posix(): hf_cache, CHECKPOINTS_MOUNT.as_posix(): checkpoints},
    timeout=RUN_TIMEOUT_S + CONTAINER_OVERHEAD_S,
)
def train(snapshot: bytes, table_files: dict[str, bytes] | None, split: bytes, stages: str, run: str) -> dict:
    """Runs train.py's ``stages`` on the replay table's files ``table_files``, or the published table train.py
    downloads when None, and the split file ``split``, from the commit in the gzipped tar ``snapshot`` unpacked over an
    emptied /workspace, with the Hub cache Volume as HF_HOME; copies what the run wrote, a failed run's included, into
    the checkpoints Volume under ``run``. Returns the run's log and its summary; raises with the log's tail when
    train.py fails."""
    run_dir = Path(CHECKPOINTS_MOUNT / run)
    if run_dir.exists():
        raise ValueError(f"the checkpoints Volume already holds a run named {run}: name a new one")
    unpack_snapshot(snapshot, WORKSPACE)
    log: list[str] = []
    with tempfile.TemporaryDirectory() as scratch:
        inputs = Path(scratch)
        split_path, output_dir = inputs / "split.json", inputs / "run"
        table_dir = None
        if table_files is not None:
            table_dir = inputs / "table"
            table_dir.mkdir()
            for name, content in table_files.items():
                (table_dir / name).write_bytes(content)
        split_path.write_bytes(split)
        # The datasets cache stays on the container's disk, so the Volume keeps the Hub's downloads alone.
        env = build_workspace_env(WORKSPACE) | {
            "HF_HOME": HF_CACHE_MOUNT.as_posix(),
            "HF_DATASETS_CACHE": str(inputs / "datasets"),
        }
        command = build_train_command(WORKSPACE, table_dir, split_path, output_dir, stages)
        try:
            _run_logged(command, WORKSPACE, env, log, RUN_TIMEOUT_S)
        finally:
            # Kept when a stage fails too: the data and the stages before it are paid for.
            if output_dir.exists():
                shutil.copytree(output_dir, run_dir)
                checkpoints.commit()
        summary = json.loads((output_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
    return {"log": "\n".join(log) + "\n", "summary": summary}


def _has_run(name: str) -> bool:
    """Whether the checkpoints Volume holds anything under run ``name``."""
    try:
        checkpoints.listdir(name)
    except modal.exception.NotFoundError:
        return False
    return True


@app.local_entrypoint()
def main(*arguments: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, help=TABLE_HELP)
    parser.add_argument("--split", type=Path, required=True, help="The scenario split's JSON file.")
    parser.add_argument(
        "--run", required=True, help="The run's name, under which the checkpoints Volume keeps what it writes."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="A directory outside the repository, holding no run's log or summary yet, to write this run's to.",
    )
    parser.add_argument(
        "--stages",
        default=",".join(DEFAULT_STAGES),
        help="The stages train.py runs: the first one, or every one in order (default: %(default)s).",
    )
    parser.add_argument("--commit", default="HEAD", help="Commit whose train.py runs (default: %(default)s).")
    options = parser.parse_args(arguments)
    log_path, summary_path = options.output_dir / LOG_FILE, options.output_dir / SUMMARY_FILE
    try:
        validate_run_name(options.run)
        stages = parse_stages(options.stages)
        reject_output_dir(options.output_dir, (log_path, summary_path))
        table_dir = resolve_table_dir(options.table)
        # The split train.py takes, checked against the table: refused here, before a GPU starts.
        load_scenario_split(options.split, load_replay_table(table_dir))
        commit = resolve_commit(options.commit)
        if _has_run(options.run):
            raise ValueError(
                f"the checkpoints Volume {CHECKPOINTS_VOLUME} already holds a run named {options.run}: name a new one"
            )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    snapshot = build_snapshot(commit)
    # With no --table nothing is shipped: train.py downloads the published table, as from a clean checkout.
    table_files = None
    if options.table is not None:
        table_files = {name: (options.table / name).read_bytes() for name in (TABLE_FILE, RUNS_FILE)}
    split = options.split.read_bytes()
    options.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"commit {commit}: stages {','.join(stages)} on one {GPU}, into {CHECKPOINTS_VOLUME}/{options.run}", flush=True
    )
    started = time.monotonic()
    result = train.remote(snapshot, table_files, split, ",".join(stages), options.run)
    summary = {
        "commit": commit,
        "table": str(table_dir),
        "split": str(options.split),
        "run": options.run,
        "volume": CHECKPOINTS_VOLUME,
        "gpu": GPU,
        "wall_s": round(time.monotonic() - started, 1),
        "train": result["summary"],
    }
    with log_path.open("x", encoding="utf-8") as file:
        file.write(result["log"])
    with summary_path.open("x", encoding="utf-8") as file:
        file.write(f"{json.dumps(summary, indent=2)}\n")
    print("\n".join(result["log"].splitlines()[-LOG_TAIL_LINES:]), flush=True)
    print(f"log and summary in {options.output_dir}", flush=True)
