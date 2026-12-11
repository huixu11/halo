#!/usr/bin/env python
"""What a SparkPilot end-to-end run derives from its flags without Halo, so the host runs these tests: the model the
server loads, a Hub model by its id or a checkpoint by its directory's path in a Modal Volume, refused when the id is
no <name> or <org>/<name>, or the path is a Windows path or holds an empty, . or .. segment; the checkpoints the server
refuses, by their files; the server settings left once the arguments naming the model are set aside; and the scripted
command over a rows file of its own."""

import json
import re
from pathlib import PurePosixPath

import pytest

from scripts.environments.sparkpilot.episode_run import (
    SCRIPTED_SCRIPT,
    build_scripted_command,
    build_serve_command,
    parse_rows,
    reject_unservable_checkpoint,
    resolve_serve_settings,
    resolve_served_model,
    resolve_volume_path,
)

MOUNT = PurePosixPath("/model-volume")
VOLUME = "sparkpilot-sft"
CHECKPOINT = "/checkpoints/run/checkpoint-5"
TRAJECTORIES = PurePosixPath("/run/trajectories.jsonl")
# The files of a gathered checkpoint as an SFT run saves it.
GATHERED = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "model.safetensors.index.json",
)


@pytest.mark.parametrize(
    "model",
    ["nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "gpt2", "Qwen/Qwen2.5-7B_test"],
    ids=["org", "bare", "dot and underscore"],
)
def test_a_hub_model_is_loaded_and_served_by_its_id(model):
    assert resolve_served_model(model, None, MOUNT) == (model, model)


@pytest.mark.parametrize("model", [CHECKPOINT, CHECKPOINT.lstrip("/")], ids=["leading /", "no leading /"])
def test_a_checkpoint_in_a_volume_loads_from_its_mount_and_is_served_under_the_volumes_name_and_its_path(model):
    assert resolve_volume_path(model) == "checkpoints/run/checkpoint-5"
    assert resolve_served_model(model, VOLUME, MOUNT) == (
        "/model-volume/checkpoints/run/checkpoint-5",
        "sparkpilot-sft/checkpoints/run/checkpoint-5",
    )


@pytest.mark.parametrize(
    "model",
    [
        CHECKPOINT,
        "/checkpoint-5",
        CHECKPOINT.lstrip("/"),
        "org/",
        "",
        "C:/Program Files/Git/checkpoints/run/checkpoint-5",
        "c:checkpoints",
        "checkpoints\\run",
        ".",
        "..",
        "./checkpoint-5",
        "~/checkpoint-5",
        "my model",
        "org/name@main",
        "org/name:main",
        "checkpoints/*",
    ],
    ids=[
        "path",
        "leading /",
        "more than two segments",
        "trailing /",
        "empty",
        "drive letter",
        "drive letter alone",
        "backslash",
        "dot",
        "dot dot",
        "dot segment",
        "home",
        "space",
        "revision",
        "colon",
        "glob",
    ],
)
def test_a_model_that_is_no_hub_id_is_refused_naming_the_volume_flag(model):
    """A Hub id is ``name`` or ``org/name``, each of one or more letters, digits, ``.``, ``_`` and ``-``, and neither
    ``.`` nor ``..``."""
    refusal = (
        f"--model {model} is no Hub id, which is <name> or <org>/<name>: for a checkpoint in a Modal Volume pass "
        f"--model_volume naming the Volume and --model its directory's path from the Volume's root, such as "
        f"checkpoints/<run>/checkpoint-<step>"
    )
    with pytest.raises(ValueError, match=re.escape(refusal)):
        resolve_served_model(model, None, MOUNT)


@pytest.mark.parametrize(
    "model",
    ["C:/Program Files/Git/checkpoints/run/checkpoint-5", "D:checkpoints/run", "checkpoints\\run\\checkpoint-5"],
    ids=["Git Bash rewrite", "drive letter", "backslashes"],
)
def test_a_windows_path_in_a_volume_is_refused_naming_git_bash_and_the_spelling_to_pass(model):
    """Git Bash rewrites an argument that starts with / into a path under its own install."""
    refusal = (
        f"--model {model}: under --model_volume it is the checkpoint directory's path from the Volume's root, and "
        f"this is a Windows path, as Git Bash makes of an argument that starts with /: write it with / between its "
        f"directories and without its leading /, such as checkpoints/<run>/checkpoint-<step>"
    )
    with pytest.raises(ValueError, match=re.escape(refusal)):
        resolve_served_model(model, VOLUME, MOUNT)


@pytest.mark.parametrize("model", ["", "/", "//checkpoints/run", "checkpoints//checkpoint-5", f"{CHECKPOINT}/"])
def test_a_volume_path_with_an_empty_segment_is_refused(model):
    refusal = (
        f"--model {model}: its path in the Volume holds an empty segment, from a doubled or trailing / or no path at "
        f"all: name the checkpoint directory"
    )
    with pytest.raises(ValueError, match=re.escape(refusal)):
        resolve_served_model(model, VOLUME, MOUNT)


@pytest.mark.parametrize("model", [".", "..", "/checkpoints/./checkpoint-5", "checkpoints/../checkpoint-5"])
def test_a_volume_path_with_a_dot_or_dot_dot_segment_is_refused(model):
    refusal = (
        f"--model {model}: its path in the Volume holds a . or .. segment, so the served name would not be the "
        f"directory's path and the server could load from outside the Volume"
    )
    with pytest.raises(ValueError, match=re.escape(refusal)):
        resolve_served_model(model, VOLUME, MOUNT)


def test_a_checkpoint_holding_its_config_its_tokenizers_and_safetensors_weights_is_servable():
    """Sharded or in one file, the weights are safetensors."""
    reject_unservable_checkpoint(CHECKPOINT, VOLUME, GATHERED)
    single_file = ["config.json", "tokenizer_config.json", "model.safetensors"]
    reject_unservable_checkpoint(CHECKPOINT, VOLUME, single_file)


@pytest.mark.parametrize(
    ("dropped", "missing"),
    [
        (["config.json"], "config.json"),
        (["tokenizer_config.json"], "tokenizer_config.json"),
        (["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"], "*.safetensors weights"),
        (GATHERED, "config.json, tokenizer_config.json, *.safetensors weights"),
    ],
    ids=["config", "tokenizer config", "weights", "everything"],
)
def test_a_checkpoint_missing_its_config_its_tokenizers_or_its_weights_is_refused_naming_each(dropped, missing):
    """The weights' index alone holds no weights."""
    refusal = (
        f"--model {CHECKPOINT} in the Modal Volume sparkpilot-sft holds no {missing}: pass the directory of a gathered "
        f"checkpoint, which holds its config, tokenizer and weights"
    )
    with pytest.raises(ValueError, match=re.escape(refusal)):
        reject_unservable_checkpoint(CHECKPOINT, VOLUME, [name for name in GATHERED if name not in dropped])


def test_the_serve_settings_are_the_command_less_the_models_path_served_name_and_chat_template():
    """A Hub model with a template the run ships and a checkpoint with its own serve under the same settings."""
    hub = build_serve_command("org/base", "org/base", 8000, max_model_len=32768, chat_template="/t/chat.jinja")
    checkpoint = build_serve_command("/model-volume/c", "sparkpilot-sft/c", 8000, max_model_len=32768)
    settings = resolve_serve_settings(hub)
    named = ["org/base", "--served-model-name", "org/base", "--chat-template", "/t/chat.jinja"]
    assert settings == [part for part in hub if part not in named]
    assert [part for part in hub if part not in settings] == named
    assert resolve_serve_settings(checkpoint) == settings


@pytest.mark.parametrize(
    "changed",
    [{"max_model_len": 16384}, {"extra_args": ["--max-num-seqs", "2"]}, {"port": 9000}],
    ids=["max model length", "serve args", "port"],
)
def test_serve_settings_hold_every_argument_but_those_naming_the_model(changed):
    given = {"port": 8000, "max_model_len": 32768} | changed
    command = build_serve_command("org/base", "org/base", given.pop("port"), **given)
    reference = build_serve_command("org/base", "org/base", 8000, max_model_len=32768)
    assert resolve_serve_settings(command) != resolve_serve_settings(reference)


def test_the_scripted_command_reads_the_dataset_given_and_its_own_default_otherwise():
    rows = PurePosixPath("/run/rows.jsonl")
    command = build_scripted_command(TRAJECTORIES, env_kwargs={}, start="any", num_examples=0, dataset=rows)
    assert command[:2] == ["python", SCRIPTED_SCRIPT]
    assert command[command.index("--dataset") + 1] == str(rows)
    assert command[-2:] == ["--save_trajectories", str(TRAJECTORIES)]
    assert "--dataset" not in build_scripted_command(TRAJECTORIES, env_kwargs={}, start="any", num_examples=0)


ROW_A = {"spark_job_id": "a|none|r0", "job": "a", "fault": "none", "prompt": "Fix a. Now."}
ROW_B = {"spark_job_id": "b|none|r0", "job": "b", "fault": "none"}


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["LF", "CRLF"])
def test_a_rows_file_is_read_as_one_json_object_per_line_with_blank_lines_skipped(newline):
    text = newline.join([json.dumps(ROW_A, ensure_ascii=False), "", json.dumps(ROW_B), ""])
    assert parse_rows(text, "rows.jsonl") == [ROW_A, ROW_B]


@pytest.mark.parametrize(
    ("text", "refusal"),
    [
        (f"{json.dumps(ROW_A)}\n[1, 2]\n", "line 2 of rows.jsonl is no JSON object"),
        (f"{json.dumps(ROW_A)}\nnot json\n", "line 2 of rows.jsonl is no JSON"),
        ("", "rows.jsonl holds no eval row"),
        ("\n\n", "rows.jsonl holds no eval row"),
        (
            '{"spark_job_id": "a|none|r0", "fault": "none"}\n',
            "line 1 of rows.jsonl holds no job: an eval row names its spark_job_id, job and fault",
        ),
        ('{"spark_job_id": 7, "job": "a", "fault": "none"}\n', "line 1 of rows.jsonl holds no spark_job_id"),
        (
            f"{json.dumps(ROW_A)}\n{json.dumps(ROW_B)}\n{json.dumps(ROW_A)}\n",
            "line 3 of rows.jsonl repeats the spark_job_id 'a|none|r0' of line 1: a run plays each row once",
        ),
    ],
    ids=["an array", "no JSON", "empty", "blank lines", "no job", "a number for spark_job_id", "a repeated row"],
)
def test_a_rows_file_with_a_line_that_is_no_eval_row_is_refused_naming_the_line(text, refusal):
    with pytest.raises(ValueError, match=re.escape(refusal)):
        parse_rows(text, "rows.jsonl")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
