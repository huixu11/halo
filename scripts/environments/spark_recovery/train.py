"""Trains the Spark recovery policy in one command: writes the training data of a split's train scenarios, then runs
SFT with LoRA on the base and merges it; ``--stages sft,grpo`` goes on to offline GRPO with LoRA on the merged SFT
model and merges that. Usage: ``python scripts/environments/spark_recovery/train.py [--table <dir>] --split <file>
--output_dir <dir> [--stages sft,grpo]`` keeps the data, each stage's adapter checkpoints and merged checkpoint, and
summary.json in the output directory, outside the repository."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/environments/spark_recovery/train.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.environments.spark_recovery.published_table import TABLE_HELP, resolve_table_dir  # noqa: E402
from scripts.environments.spark_recovery.replay_table import load_replay_table  # noqa: E402
from scripts.environments.spark_recovery.repository import build_workspace_env, reject_output_dir  # noqa: E402
from scripts.environments.spark_recovery.scenario_split import load_scenario_split  # noqa: E402
from scripts.environments.spark_recovery.training_data import (  # noqa: E402
    CANDIDATES,
    DRAW_SEED,
    GRPO_FILE,
    SFT_FILE,
    build_row_summary,
    build_training_rows,
    save_rows,
)
from scripts.environments.spark_recovery.training_run import (  # noqa: E402
    DATA_DIR,
    DEFAULT_STAGES,
    STAGE_RECIPES,
    SUMMARY_FILE,
    Stage,
    build_merge_command,
    build_stage_command,
    logged_steps,
    parse_stages,
    require_final_checkpoint,
    run_outputs,
    stage_dirs,
)


def _run(command: list[str], cwd: Path, env: dict[str, str]) -> float:
    """Runs ``command`` from ``cwd``, its output joining this process's, and returns its wall time in seconds. Raises
    CalledProcessError when it exits with an error."""
    print(f"running {shlex.join(command)}", flush=True)
    started = time.monotonic()
    subprocess.run(command, cwd=cwd, env=env, check=True)
    return time.monotonic() - started


def _train_stage(stage: Stage, output_dir: Path, env: dict[str, str]) -> dict[str, object]:
    """Trains stage ``stage`` of the run in ``output_dir`` and merges its final adapter checkpoint into the model it
    trained. Returns the stage's recipe, its final adapter checkpoint and its merged checkpoint relative to
    ``output_dir``, the wall times of its training and of its merge, and every training step its trainer logged."""
    data_dir = output_dir / DATA_DIR
    adapter_dir, merged_dir = stage_dirs(output_dir, stage)
    train_s = _run(build_stage_command(REPO_ROOT, stage, output_dir), data_dir, env)
    final = require_final_checkpoint(adapter_dir)
    merge_s = _run(build_merge_command(REPO_ROOT, final, merged_dir), data_dir, env)
    trainer_state = json.loads((final / "trainer_state.json").read_text(encoding="utf-8"))
    return {
        "recipe": STAGE_RECIPES[stage].recipe,
        "adapter": final.relative_to(output_dir).as_posix(),
        "merged": merged_dir.relative_to(output_dir).as_posix(),
        "train_s": round(train_s, 1),
        "merge_s": round(merge_s, 1),
        "log": logged_steps(trainer_state),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, help=TABLE_HELP)
    parser.add_argument("--split", type=Path, required=True, help="The scenario split's JSON file.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="A directory outside the repository, holding no earlier run's output, to write this run's to.",
    )
    parser.add_argument(
        "--stages",
        default=",".join(DEFAULT_STAGES),
        help="The stages to run: the first one, or every one in order (default: %(default)s).",
    )
    options = parser.parse_args(argv)
    try:
        stages = parse_stages(options.stages)
        reject_output_dir(options.output_dir, run_outputs(options.output_dir))
        table_dir = resolve_table_dir(options.table)
        table = load_replay_table(table_dir)
        split = load_scenario_split(options.split, table)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    output_dir = options.output_dir.resolve()
    started = time.monotonic()
    sft_rows, grpo_rows = build_training_rows(table, split, CANDIDATES, DRAW_SEED)
    data_dir = output_dir / DATA_DIR
    data_dir.mkdir(parents=True)
    save_rows(sft_rows, data_dir / SFT_FILE)
    save_rows(grpo_rows, data_dir / GRPO_FILE)
    print(
        f"{len(sft_rows)} SFT rows and {len(grpo_rows)} GRPO rows of {CANDIDATES} candidates in {data_dir}", flush=True
    )
    summary: dict[str, object] = {
        "table": str(table_dir),
        "split": str(options.split),
        "candidates": CANDIDATES,
        "draw_seed": DRAW_SEED,
        "rows": build_row_summary(table, sft_rows, grpo_rows),
        "data_s": round(time.monotonic() - started, 1),
    }
    # Each stage runs as its recipe's launch line runs it, with expandable segments.
    env = build_workspace_env(REPO_ROOT) | {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    summary["stages"] = {stage: _train_stage(stage, output_dir, env) for stage in stages}
    summary["wall_s"] = round(time.monotonic() - started, 1)
    with (output_dir / SUMMARY_FILE).open("x", encoding="utf-8") as file:
        file.write(f"{json.dumps(summary, indent=2)}\n")
    print(f"summary in {output_dir / SUMMARY_FILE}", flush=True)


if __name__ == "__main__":
    main()
