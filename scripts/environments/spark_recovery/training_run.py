"""A Spark recovery training run apart from Modal: its stages, each a Halo recipe trained with LoRA and merged into the
model it trained, in order; the run's name and its directory, holding the training data, each stage's adapter
checkpoints and merged checkpoint, and the run's summary; the commands it runs; and what its checkpoints logged."""

from __future__ import annotations

import re
import sys
from pathlib import Path, PurePath
from typing import Literal, NamedTuple, get_args

Stage = Literal["sft", "grpo"]
# In the order a run takes them: the first trains the base its recipe names, each later one the merged checkpoint of
# the stage before it.
STAGES: tuple[Stage, ...] = get_args(Stage)
# What a run trains unless --stages names more: the submitted policy is the merged SFT checkpoint.
DEFAULT_STAGES: tuple[Stage, ...] = ("sft",)
TRAIN_SCRIPT = "scripts/environments/spark_recovery/train.py"
MERGE_SCRIPT = "scripts/after_training/merge_peft_adapters.py"
DATA_DIR = "data"
SUMMARY_FILE = "summary.json"
# One path component, so a run's directory never reaches outside the Volume or hides in it.
_RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class StageRecipe(NamedTuple):
    """The Halo entry script a stage runs and the recipe it trains, both relative to the repository root."""

    script: str
    recipe: str


STAGE_RECIPES: dict[Stage, StageRecipe] = {
    "sft": StageRecipe("scripts/training/sft.py", "examples/sft/qwen3/qwen3-4b-spark-recovery-lora.yaml"),
    "grpo": StageRecipe(
        "scripts/training/grpo/offline.py",
        "examples/grpo/offline/qwen3/offline-grpo-qwen3-4b-spark-recovery-lora.yaml",
    ),
}


def validate_run_name(name: str) -> None:
    """Raises ValueError unless ``name`` is one directory name of letters, digits, ``.``, ``_`` and ``-`` that starts
    with a letter or a digit."""
    if not _RUN_NAME.fullmatch(name):
        raise ValueError(
            f"a run's name is one name of letters, digits, '.', '_' and '-' that starts with a letter or a digit, not "
            f"{name!r}"
        )


def parse_stages(text: str) -> tuple[Stage, ...]:
    """The stages of a comma-separated list such as ``sft,grpo``. Raises ValueError unless they are the first stages
    of :data:`STAGES`, in its order: each stage trains the merged checkpoint of the one before it."""
    stages = tuple(text.split(","))
    if stages != STAGES[: len(stages)]:
        choices = " or ".join(",".join(STAGES[:count]) for count in range(1, len(STAGES) + 1))
        raise ValueError(
            f"--stages takes {choices}: each stage trains the merged checkpoint of the one before it, not {text!r}"
        )
    return stages


def parse_checkpoint(text: str) -> tuple[str, Stage]:
    """The run and the stage of ``<run>/<stage>``, which names the merged checkpoint a run kept after that stage.
    Raises ValueError on anything else."""
    run, _, stage = text.partition("/")
    if not _RUN_NAME.fullmatch(run) or stage not in STAGES:
        raise ValueError(
            f"--checkpoint takes <run>/<stage>: a training run's name and one of its stages ({', '.join(STAGES)}), "
            f"not {text!r}"
        )
    return run, stage


def run_outputs(output_dir: Path) -> list[Path]:
    """What a run writes into ``output_dir``: the training data's directory, a directory per stage and the summary."""
    return [output_dir / DATA_DIR, *(output_dir / stage for stage in STAGES), output_dir / SUMMARY_FILE]


def stage_dirs[P: PurePath](run_dir: P, stage: Stage) -> tuple[P, P]:
    """Where stage ``stage`` of the run in ``run_dir``, a local output directory or the run's place in the
    checkpoints Volume, keeps the adapter checkpoints its trainer saves and the merged checkpoint of the last one."""
    return run_dir / stage / "adapter", run_dir / stage / "merged"


def build_train_command(
    workspace: PurePath, table: PurePath | None, split: PurePath, output_dir: PurePath, stages: str
) -> list[str]:
    """The run of ``stages`` on the replay table in ``table``, or the published one train.py downloads when None, and
    the split file ``split`` into ``output_dir``, by train.py in ``workspace``."""
    command = ["python", str(workspace / TRAIN_SCRIPT)]
    if table is not None:
        command += ["--table", str(table)]
    return [*command, "--split", str(split), "--output_dir", str(output_dir), "--stages", stages]


def build_stage_command(repo: PurePath, stage: Stage, output_dir: PurePath) -> list[str]:
    """The training of stage ``stage`` of the run in ``output_dir``: the stage's Halo script on its recipe, as one
    process of this interpreter, saving to the stage's adapter directory. A stage after the first trains the merged
    checkpoint of the stage before it in place of the base its recipe names. It runs from the run's data directory,
    where the recipe reads its dataset by file name."""
    entry = STAGE_RECIPES[stage]
    command = [sys.executable, str(repo / entry.script), str(repo / entry.recipe)]
    command.append(f"--output_dir={stage_dirs(output_dir, stage)[0]}")
    if index := STAGES.index(stage):
        command.append(f"--model_name_or_path={stage_dirs(output_dir, STAGES[index - 1])[1]}")
    return command


def build_merge_command(repo: PurePath, adapter_dir: PurePath, merged_dir: PurePath) -> list[str]:
    """Halo's merge script folding the adapter checkpoint ``adapter_dir`` into the base it names, written to
    ``merged_dir``, as one process of this interpreter."""
    return [
        sys.executable,
        str(repo / MERGE_SCRIPT),
        "--adapter_dir",
        str(adapter_dir),
        "--output_dir",
        str(merged_dir),
    ]


def require_final_checkpoint(adapter_dir: Path) -> Path:
    """The stage's last complete checkpoint in ``adapter_dir``: the ``checkpoint-<step>`` directory of the highest
    step that holds trainer_state.json, which a save writes last. Raises ValueError when there is none."""
    complete = {
        int(path.name.removeprefix("checkpoint-")): path
        for path in adapter_dir.glob("checkpoint-*")
        if path.name.removeprefix("checkpoint-").isdigit() and (path / "trainer_state.json").is_file()
    }
    if not complete:
        raise ValueError(
            f"{adapter_dir} holds no complete checkpoint to merge: give the recipe a save_strategy that saves at the "
            "end of training"
        )
    return complete[max(complete)]


def logged_steps(trainer_state: dict) -> list[dict]:
    """Every entry a checkpoint's trainer_state.json logged for a training step, the ones carrying its training loss,
    in the order logged."""
    return [entry for entry in trainer_state["log_history"] if "loss" in entry]
