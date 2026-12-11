#!/usr/bin/env python
"""One stage of SparkPilot post-training apart from Modal: the shipped recipes take the collected file in place of
their one dataset placeholder, the GRPO stage starts from the checkpoint it is given, and the collection and
evaluation commands parse under the scripts they run."""

import sys
from pathlib import PurePosixPath
from unittest import mock

import pytest

from halo.environments.tasks.sparkpilot_service import evaluate, offline
from scripts.environments.sparkpilot.training_run import (
    RECIPES,
    RUNS_MOUNT,
    build_collect_command,
    build_evaluate_command,
    build_open_swe_command,
    build_train_command,
    fill_recipe_dataset,
    run_dir,
)
from tests.common.repo import REPO_ROOT

URL = "https://server.example"
RUN = RUNS_MOUNT / "collect-instruct"


@pytest.mark.parametrize("stage", sorted(RECIPES))
def test_shipped_recipe_takes_the_collected_file(stage):
    recipe = (REPO_ROOT / RECIPES[stage]).read_text()
    filled = fill_recipe_dataset(recipe, RUN / "rows.jsonl")
    assert "path/to/" not in filled
    assert f"dataset:\n- {RUN / 'rows.jsonl'}\n" in filled
    # Everything else, comments included, is the recipe's own.
    assert filled.replace(f"- {RUN / 'rows.jsonl'}", "") == recipe.replace(
        next(line for line in recipe.splitlines() if line.startswith("- path/to/")), ""
    )


def test_recipe_without_exactly_one_placeholder_is_refused():
    with pytest.raises(ValueError, match="0 dataset placeholders"):
        fill_recipe_dataset("dataset:\n- data/train.jsonl\n", RUN / "rows.jsonl")
    with pytest.raises(ValueError, match="2 dataset placeholders"):
        fill_recipe_dataset("dataset:\n- path/to/a.jsonl\n- path/to/b.jsonl\n", RUN / "rows.jsonl")


def test_grpo_starts_from_the_given_checkpoint_and_sft_from_the_recipe():
    output = RUNS_MOUNT / "grpo-1" / "output"
    checkpoint = "/runs/sft-1/output/checkpoint-120"
    grpo = build_train_command("grpo", PurePosixPath("/runs/grpo-1/recipe.yaml"), output, model=checkpoint, nproc=8)
    assert grpo[:3] == ["torchrun", "--nproc_per_node=8", "scripts/training/grpo/offline.py"]
    assert f"--model_name_or_path={checkpoint}" in grpo and f"--output_dir={output}" in grpo
    assert "--report_to=none" in grpo
    sft = build_train_command("sft", PurePosixPath("/runs/sft-1/recipe.yaml"), output, model=None, nproc=8)
    assert sft[2] == "scripts/training/sft.py"
    assert not any(arg.startswith("--model_name_or_path") for arg in sft)


def test_overrides_come_last_and_an_sft_can_start_from_another_sft():
    output = RUNS_MOUNT / "spark-sft" / "output"
    general = "/runs/general-sft/output/checkpoint-50"
    command = build_train_command(
        "sft", PurePosixPath("/r.yaml"), output, model=general, nproc=8, extra_args=["--max_length=16384"]
    )
    assert command[-2:] == [f"--model_name_or_path={general}", "--max_length=16384"]


def test_open_swe_writes_the_rows_the_sft_stage_reads():
    command = build_open_swe_command(RUNS_MOUNT / "open-swe", ["--max_trajectories", "10"])
    assert command[:2] == ["python", "scripts/environments/sparkpilot/open_swe_traces.py"]
    assert command[command.index("--out") + 1] == "/runs/open-swe/sft.jsonl"
    assert (REPO_ROOT / command[1]).is_file() and command[-2:] == ["--max_trajectories", "10"]


@pytest.mark.parametrize("name", ["", "../escape", "a/b", "-flag", ".hidden"])
def test_run_name_is_one_plain_segment(name):
    with pytest.raises(ValueError, match="--run"):
        run_dir(name)


def _parse(module, command):
    """``command`` (``python -m <module> ...``) through the module's own parser, stopped before it runs."""
    with (
        mock.patch.object(sys, "argv", [module.__file__, *command[3:]]),
        mock.patch.object(module.asyncio, "run", return_value={}),
    ):
        module.main()


def test_commands_parse_under_their_scripts(tmp_path, monkeypatch):
    monkeypatch.setattr(offline, "build_environment", mock.Mock())
    monkeypatch.setattr(evaluate, "build_environment", mock.Mock())
    collect = build_collect_command("nvidia/model", URL, RUN, sft=True, extra_args=["--limit", "50"])
    assert collect[:3] == ["python", "-m", "halo.environments.tasks.sparkpilot_service.offline"]
    assert collect[collect.index("--base-url") + 1] == f"{URL}/v1"
    assert collect[collect.index("--sft-out") + 1] == str(RUN / "sft.jsonl")
    _parse(offline, collect)
    assert "--sft-out" not in build_collect_command("m", URL, RUN, sft=False)
    _parse(evaluate, build_evaluate_command("nvidia/model", URL, RUN, ["--samples", "2"]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
