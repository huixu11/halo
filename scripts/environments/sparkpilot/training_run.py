"""One stage of SparkPilot post-training, apart from Modal: where a run's files sit on the runs volume, the collection
and evaluation commands a served policy runs under, the recipe of a training stage with its dataset placeholder
filled, the base the SFT recipe names and the command copying trained rows of its chat tokens into it, the training
command, and the commands that record Spark runs for the replay table."""

from __future__ import annotations

import json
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
OPEN_SWE_SCRIPT = "scripts/environments/sparkpilot/open_swe_traces.py"
COPY_ROWS_SCRIPT = "scripts/before_training/copy_token_rows.py"
# The Instruct release of the SFT recipe's Base, same tokenizer: it trained these tokens' rows, the Base did not.
ROWS_DONOR = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
# The tokens an SFT row ends a turn and calls a tool with, where the Base's rows emit a reserved token instead.
ROWS_TOKENS = ("<|im_end|>", "<tool_call>", "</tool_call>")
SPARK_CHECK_REPORT = "spark_check.json"
# What a record run writes under its run directory: the runs, the commit snapshot its workers unpack, and the plans
# and key-skew stats show_plan and inspect_skew serve.
RECORD_FILE = "replay.jsonl"
RECORD_SNAPSHOT = "snapshot.tar.gz"
PLANS_FILE = "plans.jsonl"
SKEW_FILE = "skew.jsonl"
# The file of a collection run each training stage trains on.
STAGE_DATA = {"sft": "sft.jsonl", "grpo": "rows.jsonl"}
# A recipe's dataset entry the run fills: the one `- path/to/<file>.jsonl` line under `dataset:`.
_DATASET_PLACEHOLDER = re.compile(r"^- path/to/[^\s]+\.jsonl$", re.MULTILINE)
# A recipe's top-level model_name_or_path, a plain scalar with an optional comment after it.
_RECIPE_MODEL = re.compile(r"^model_name_or_path:[ \t]*([^\s\"'#]+)[ \t]*(?:#.*)?$", re.MULTILINE)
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


def build_open_swe_command(run: PurePosixPath, extra_args: Sequence[str] = ()) -> list[str]:
    """The Open-SWE-Traces conversion, writing the general agent SFT rows to ``sft.jsonl`` under ``run``, with
    ``extra_args`` last."""
    return ["python", OPEN_SWE_SCRIPT, "--out", str(run / STAGE_DATA["sft"]), *extra_args]


def build_spark_check_command(run: PurePosixPath, extra_args: Sequence[str] = ()) -> list[str]:
    """The real-Spark environment check, writing its report to ``spark_check.json`` under ``run``, with
    ``extra_args`` last."""
    return ["python", "-m", f"{SPARK_SERVICE_MODULE}.spark_check", "--out", str(run / SPARK_CHECK_REPORT), *extra_args]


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


def require_recipe_model(recipe: str) -> str:
    """The checkpoint ``recipe`` starts from, its top-level ``model_name_or_path``. Raises ValueError unless the recipe
    names exactly one, unquoted."""
    models = _RECIPE_MODEL.findall(recipe)
    if len(models) != 1:
        raise ValueError(
            f"the recipe holds {len(models)} top-level, unquoted model_name_or_path entries; the rows stage copies the "
            "one checkpoint it names"
        )
    return models[0]


def build_rows_command(base: str, run: PurePosixPath) -> list[str]:
    """The copy of the checkpoint ``base`` into ``model`` under ``run``, holding ROWS_DONOR's rows of ROWS_TOKENS."""
    return [
        "python",
        COPY_ROWS_SCRIPT,
        "--model_id",
        base,
        "--donor_id",
        ROWS_DONOR,
        "--tokens",
        *ROWS_TOKENS,
        "--output_dir",
        str(run / "model"),
    ]


def build_train_command(
    stage: str,
    recipe: PurePosixPath,
    output_dir: PurePosixPath,
    *,
    model: str,
    nproc: int,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """``torchrun`` of ``stage``'s training script on ``recipe`` across ``nproc`` GPUs, saving under ``output_dir``,
    starting from ``model``, logging to no service, with ``extra_args`` (``--key=value`` overrides) last."""
    command = [
        "torchrun",
        f"--nproc_per_node={nproc}",
        TRAINING_SCRIPTS[stage],
        str(recipe),
        f"--output_dir={output_dir}",
        "--report_to=none",
        f"--model_name_or_path={model}",
    ]
    return [*command, *extra_args]


def build_record_specs_command(jobs: Sequence[str], repeats: int) -> list[str]:
    """Lists one JSON line per run of every code variant and grid cell of ``jobs``, ``repeats`` runs each."""
    return ["python", "-m", f"{SPARK_SERVICE_MODULE}.runner", "specs", "--job", *jobs, "--reps", str(repeats)]


def build_record_run_command(spec: dict, host: str) -> list[str]:
    """Runs the job of one ``spec`` line on real Spark and prints its record last, with ``host`` as env.host."""
    return [
        "python",
        "-m",
        f"{SPARK_SERVICE_MODULE}.runner",
        "run",
        "--job",
        spec["job"],
        "--config",
        json.dumps(spec["config"]),
        "--run-idx",
        str(spec["run_idx"]),
        "--rewrite",
        spec["rewrite"],
        "--host",
        host,
    ]


def build_plans_command(run: PurePosixPath) -> list[str]:
    """Records every job's plans and key-skew stats under ``run``."""
    return [
        "python",
        "-m",
        f"{SPARK_SERVICE_MODULE}.plans",
        "--out",
        str(run / PLANS_FILE),
        "--skew-out",
        str(run / SKEW_FILE),
    ]
