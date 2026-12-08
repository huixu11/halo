"""One stage of SparkPilot post-training, apart from Modal: where a run's files sit on the runs volume, the collection
and evaluation commands a served policy runs under, the recipe of a training stage with its dataset placeholder
filled, and the training command."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import PurePosixPath

# Where every container mounts the runs volume.
RUNS_MOUNT = PurePosixPath("/runs")
SPARK_SERVICE_MODULE = "halo.environments.tasks.sparkpilot_service"
SFT_RECIPE = "examples/sft/nemotron_h/nemotron-3.5-lightning-base-sparkpilot-ep8-full.yaml"
GRPO_RECIPE = "examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-base-sparkpilot-ep8.yaml"
TRAINING_SCRIPTS = {"sft": "scripts/training/sft.py", "grpo": "scripts/training/grpo/offline.py"}
RECIPES = {"sft": SFT_RECIPE, "grpo": GRPO_RECIPE}
# The file of a collection run each training stage trains on.
STAGE_DATA = {"sft": "sft.jsonl", "grpo": "rows.jsonl"}
# A recipe's dataset entry the run fills: the one `- path/to/<file>.jsonl` line under `dataset:`.
_DATASET_PLACEHOLDER = re.compile(r"^- path/to/[^\s]+\.jsonl$", re.MULTILINE)
_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def run_dir(run: str) -> PurePosixPath:
    """The run's directory on the runs volume. Raises ValueError on a name that is not one plain path segment."""
    if not _RUN_NAME.fullmatch(run):
        raise ValueError(
            f"--run {run!r}: name a run with letters, digits, '.', '_' and '-', starting with one of the first two"
        )
    return RUNS_MOUNT / run


def build_collect_command(
    served_name: str, server_url: str, run: PurePosixPath, *, sft: bool, extra_args: Sequence[str] = ()
) -> list[str]:
    """The offline collector against ``served_name`` at ``server_url``, writing ``rows.jsonl`` (and ``sft.jsonl`` with
    ``sft``) under ``run``, with ``extra_args`` last. It reads the server's key from $OPENAI_API_KEY."""
    command = [
        "python",
        "-m",
        f"{SPARK_SERVICE_MODULE}.offline",
        "--base-url",
        f"{server_url}/v1",
        "--model",
        served_name,
        "--out",
        str(run / STAGE_DATA["grpo"]),
    ]
    if sft:
        command += ["--sft-out", str(run / STAGE_DATA["sft"])]
    return [*command, *extra_args]


def build_evaluate_command(
    served_name: str, server_url: str, run: PurePosixPath, extra_args: Sequence[str] = ()
) -> list[str]:
    """The evaluation of ``served_name`` at ``server_url`` on the eval split, writing ``eval.jsonl`` and its summary
    under ``run``, with ``extra_args`` last. It reads the server's key from $OPENAI_API_KEY."""
    return [
        "python",
        "-m",
        f"{SPARK_SERVICE_MODULE}.evaluate",
        "--base-url",
        f"{server_url}/v1",
        "--model",
        served_name,
        "--out",
        str(run / "eval.jsonl"),
        *extra_args,
    ]


def fill_recipe_dataset(recipe: str, dataset: PurePosixPath) -> str:
    """``recipe`` with its one ``- path/to/<file>.jsonl`` dataset entry replaced by ``dataset``. Raises ValueError when
    the recipe holds no such entry or more than one."""
    entries = _DATASET_PLACEHOLDER.findall(recipe)
    if len(entries) != 1:
        raise ValueError(
            f"the recipe holds {len(entries)} dataset placeholders of the form '- path/to/<file>.jsonl'; the run "
            "fills exactly one"
        )
    return _DATASET_PLACEHOLDER.sub(f"- {dataset}", recipe)


def build_train_command(
    stage: str, recipe: PurePosixPath, output_dir: PurePosixPath, *, model: str | None, nproc: int
) -> list[str]:
    """``torchrun`` of ``stage``'s training script on ``recipe`` across ``nproc`` GPUs, saving under ``output_dir``,
    starting from ``model`` when given (the GRPO recipe's ``model_name_or_path`` is a placeholder), and logging to no
    service."""
    command = [
        "torchrun",
        f"--nproc_per_node={nproc}",
        TRAINING_SCRIPTS[stage],
        str(recipe),
        f"--output_dir={output_dir}",
        "--report_to=none",
    ]
    if model is not None:
        command.append(f"--model_name_or_path={model}")
    return command
