"""A Spark recovery training run apart from Modal: its stages in order, each a script and a recipe of the repository;
the stage lists and the checkpoints a flag names, and the default stage list, SFT alone; the run's directory;
train.py, on a given table or the published one, each stage and each merge run on flags their scripts declare, GRPO on
the merged SFT checkpoint; the final checkpoint; and the steps it logged."""

import json
import sys
from pathlib import PurePosixPath
from typing import get_args

import pytest

from scripts.environments.spark_recovery.repository import REPO_ROOT
from scripts.environments.spark_recovery.training_run import (
    DEFAULT_STAGES,
    MERGE_SCRIPT,
    STAGE_RECIPES,
    STAGES,
    TRAIN_SCRIPT,
    Stage,
    build_merge_command,
    build_stage_command,
    build_train_command,
    logged_steps,
    parse_checkpoint,
    parse_stages,
    require_final_checkpoint,
    run_outputs,
    stage_dirs,
    validate_run_name,
)
from tests.cpu.environments.spark_recovery_sources import declared_flags

WORKSPACE = PurePosixPath("/workspace")
RUN = PurePosixPath("/runs/smoke")


def test_the_stages_run_sft_then_grpo_each_on_a_script_and_a_recipe_of_the_repository():
    assert STAGES == get_args(Stage) == ("sft", "grpo")
    assert list(STAGE_RECIPES) == list(STAGES)
    for stage, entry in STAGE_RECIPES.items():
        assert (REPO_ROOT / entry.script).is_file(), stage
        assert (REPO_ROOT / entry.recipe).is_file(), stage


def test_a_stage_list_is_the_first_stages_in_order_and_the_default_sft_alone():
    assert parse_stages("sft") == ("sft",)
    assert parse_stages("sft,grpo") == ("sft", "grpo")
    assert parse_stages(",".join(DEFAULT_STAGES)) == DEFAULT_STAGES == ("sft",)
    for text in ("", "grpo", "grpo,sft", "sft,sft", "sft,grpo,grpo", "sft, grpo", "SFT"):
        with pytest.raises(ValueError, match="--stages takes sft or sft,grpo: each stage trains the merged"):
            parse_stages(text)


def test_a_run_name_is_one_directory_and_a_checkpoint_names_a_run_and_one_of_its_stages():
    for name in ("sft-smoke", "qwen3-4b_lora.r16", "2026-12-04"):
        validate_run_name(name)
        assert parse_checkpoint(f"{name}/sft") == (name, "sft")
        assert parse_checkpoint(f"{name}/grpo") == (name, "grpo")
    for name in ("", ".", "..", ".hidden", "-flag", "a/b", "../escape", "a b", "a\\b", "café", "run\n"):
        with pytest.raises(ValueError, match="a run's name is one name of letters"):
            validate_run_name(name)
    for text in ("smoke", "smoke/", "smoke/merged", "smoke/sft/merged", "/sft", "../sft", "smoke/SFT", "smoke/sft "):
        with pytest.raises(ValueError, match=r"--checkpoint takes <run>/<stage>: .* \(sft, grpo\)"):
            parse_checkpoint(text)


def test_a_run_keeps_its_data_a_directory_per_stage_and_its_summary(tmp_path):
    assert run_outputs(tmp_path) == [tmp_path / "data", tmp_path / "sft", tmp_path / "grpo", tmp_path / "summary.json"]
    assert stage_dirs(tmp_path, "sft") == (tmp_path / "sft" / "adapter", tmp_path / "sft" / "merged")
    assert stage_dirs(PurePosixPath("/checkpoints/smoke"), "grpo") == (
        PurePosixPath("/checkpoints/smoke/grpo/adapter"),
        PurePosixPath("/checkpoints/smoke/grpo/merged"),
    )


def test_the_runner_runs_train_py_on_flags_it_declares():
    inputs = PurePosixPath("/inputs")
    command = build_train_command(WORKSPACE, inputs / "table", inputs / "split.json", inputs / "run", "sft")
    assert command == [
        "python",
        "/workspace/scripts/environments/spark_recovery/train.py",
        "--table",
        "/inputs/table",
        "--split",
        "/inputs/split.json",
        "--output_dir",
        "/inputs/run",
        "--stages",
        "sft",
    ]
    published = build_train_command(WORKSPACE, None, inputs / "split.json", inputs / "run", "sft")
    assert published == [*command[:2], *command[4:]], "with no table train.py reads the published one"
    assert {argument for argument in command if argument.startswith("--")} <= declared_flags(REPO_ROOT / TRAIN_SCRIPT)


def test_each_stage_trains_its_recipe_into_its_adapter_directory_and_grpo_the_merged_sft_checkpoint():
    assert build_stage_command(WORKSPACE, "sft", RUN) == [
        sys.executable,
        "/workspace/scripts/training/sft.py",
        "/workspace/examples/sft/qwen3/qwen3-4b-spark-recovery-lora.yaml",
        "--output_dir=/runs/smoke/sft/adapter",
    ]
    assert build_stage_command(WORKSPACE, "grpo", RUN) == [
        sys.executable,
        "/workspace/scripts/training/grpo/offline.py",
        "/workspace/examples/grpo/offline/qwen3/offline-grpo-qwen3-4b-spark-recovery-lora.yaml",
        "--output_dir=/runs/smoke/grpo/adapter",
        "--model_name_or_path=/runs/smoke/sft/merged",
    ]
    adapter, merged = RUN / "sft" / "adapter" / "checkpoint-74", RUN / "sft" / "merged"
    assert build_merge_command(WORKSPACE, adapter, merged) == [
        sys.executable,
        "/workspace/scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        "/runs/smoke/sft/adapter/checkpoint-74",
        "--output_dir",
        "/runs/smoke/sft/merged",
    ]
    assert {"--adapter_dir", "--output_dir"} <= declared_flags(REPO_ROOT / MERGE_SCRIPT)


def _checkpoint(adapter_dir, step: int, *, complete: bool = True) -> None:
    checkpoint = adapter_dir / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_model.safetensors").write_bytes(b"")
    if complete:
        (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")


def test_the_final_checkpoint_is_the_highest_step_whose_trainer_state_was_written(tmp_path):
    with pytest.raises(ValueError, match="holds no complete checkpoint"):
        require_final_checkpoint(tmp_path)
    _checkpoint(tmp_path, 9)
    _checkpoint(tmp_path, 74, complete=False)
    assert require_final_checkpoint(tmp_path) == tmp_path / "checkpoint-9"
    _checkpoint(tmp_path, 37)
    (tmp_path / "checkpoint-best").mkdir()
    (tmp_path / "checkpoint-best" / "trainer_state.json").write_text("{}", encoding="utf-8")
    assert require_final_checkpoint(tmp_path) == tmp_path / "checkpoint-37"


def test_the_logged_steps_are_the_entries_carrying_a_training_loss_in_the_order_logged():
    log_history = [
        {"step": 1, "epoch": 0.03, "loss": 2.5, "learning_rate": 1e-5, "grad_norm": 3.0},
        {"step": 2, "epoch": 0.05, "loss": 2.25, "positive/logps_mean": -0.5, "num_tokens": 512.0},
        {"step": 2, "epoch": 0.05, "eval_loss": 2.0},
        {"step": 74, "epoch": 2.0, "train_loss": 1.0, "train_runtime": 60.0},
    ]
    assert logged_steps({"log_history": log_history}) == log_history[:2]
    assert logged_steps({"log_history": []}) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
