#!/usr/bin/env python
"""The commands and inputs of a SparkPilot end-to-end run as the Modal launcher builds them without Halo: the server
loads a Hub model by its id or a servable checkpoint from a Modal Volume, each command parses under the parser of the
script it runs, a flag laid over the server's or the episodes' command that would rewire the run is refused, the served
rows are each job's first config failures, and the values the launcher keeps apart from Halo match the ones Halo and
the model's release hold."""

import gzip
import json
import re
import sys
from pathlib import PurePosixPath
from typing import get_args

import pytest

from halo.environments.tasks.sparkpilot_service import client
from scripts.environments.inference import eval_env
from scripts.environments.sparkpilot import acceptance, scripted_episodes
from scripts.environments.sparkpilot.episode_run import (
    ACCEPTANCE_SCRIPT,
    BACKENDS,
    EPISODE_WORKERS,
    EPISODES_SCRIPT,
    EVAL_ROWS,
    PYSPARK_VERSION,
    SCRIPTED_SCRIPT,
    TUNABLE_EPISODE_FLAGS,
    TUNABLE_SERVE_FLAGS,
    TURN_MAX_TOKENS,
    ScriptedPolicy,
    ScriptedStart,
    build_acceptance_command,
    build_episodes_command,
    build_scripted_command,
    build_serve_command,
    reject_rewiring_episode_flags,
    reject_rewiring_serve_flags,
    reject_unservable_checkpoint,
    resolve_served_model,
    select_rows,
)
from tests.common.repo import REPO_ROOT

ROWS = PurePosixPath("/run/rows.jsonl")
TRAJECTORIES = PurePosixPath("/run/trajectories.jsonl")
REPORT = PurePosixPath("/run/report.json")
MOUNT = PurePosixPath("/model-volume")
CHECKPOINT = "/checkpoints/run/checkpoint-5"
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


def _flag(command, name):
    return command[command.index(name) + 1]


def test_a_hub_model_is_loaded_and_served_by_its_id():
    model = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
    assert resolve_served_model(model, None, MOUNT) == (model, model)


def test_a_checkpoint_in_a_volume_loads_from_its_mount_and_is_served_under_the_volumes_name_and_its_path():
    assert resolve_served_model(CHECKPOINT, "sparkpilot-sft", MOUNT) == (
        "/model-volume/checkpoints/run/checkpoint-5",
        "sparkpilot-sft/checkpoints/run/checkpoint-5",
    )


@pytest.mark.parametrize(
    "model",
    [
        "checkpoints/run/checkpoint-5",
        "/",
        "/checkpoints//checkpoint-5",
        "/checkpoints/run/checkpoint-5/",
        "/checkpoints/./checkpoint-5",
        "/checkpoints/../checkpoint-5",
    ],
)
def test_a_checkpoint_path_not_absolute_or_holding_an_empty_dot_or_dot_dot_segment_is_refused(model):
    refusal = (
        f"--model {model}: under --model_volume it is the checkpoint directory's absolute path in the Volume, such as "
        f"/checkpoints/<run>/checkpoint-<step>"
    )
    with pytest.raises(ValueError, match=re.escape(refusal)):
        resolve_served_model(model, "sparkpilot-sft", MOUNT)


def test_a_checkpoint_holding_its_config_its_tokenizers_and_safetensors_weights_is_servable():
    """Sharded or in one file, the weights are safetensors."""
    reject_unservable_checkpoint(CHECKPOINT, "sparkpilot-sft", GATHERED)
    single_file = ["config.json", "tokenizer_config.json", "model.safetensors"]
    reject_unservable_checkpoint(CHECKPOINT, "sparkpilot-sft", single_file)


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
        reject_unservable_checkpoint(CHECKPOINT, "sparkpilot-sft", [name for name in GATHERED if name not in dropped])


def test_the_server_serves_the_model_by_name_with_a_template_only_when_given():
    command = build_serve_command("org/model", "served", 8000, max_model_len=32768)
    assert command[:3] == ["vllm", "serve", "org/model"]
    assert _flag(command, "--served-model-name") == "served"
    assert _flag(command, "--max-model-len") == "32768"
    assert _flag(command, "--port") == "8000"
    assert "--chat-template" not in command

    templated = build_serve_command("org/model", "served", 8000, max_model_len=32768, chat_template="/t/chat.jinja")
    assert _flag(templated, "--chat-template") == "/t/chat.jinja"
    assert [part for part in templated if part not in ("--chat-template", "/t/chat.jinja")] == command


def test_the_server_holds_the_weights_and_the_ssm_state_in_the_dtypes_the_lightning_release_declares():
    # The release's config.json as tests/common stores it, read as a file: tests.common.nemotron_h imports the model
    # stack to read it.
    config = json.loads((REPO_ROOT / "tests/common/nemotron_h_lightning_config.json").read_text(encoding="utf-8"))
    command = build_serve_command("org/model", "served", 8000, max_model_len=32768)
    assert _flag(command, "--dtype") == config["dtype"]
    assert _flag(command, "--mamba-ssm-cache-dtype") == config["mamba_ssm_cache_dtype"]


def test_the_server_holds_as_many_sequences_as_the_episodes_keep_in_flight(monkeypatch):
    serve = build_serve_command("org/model", "served", 8000, max_model_len=32768)
    episodes = build_episodes_command(
        ROWS, "org/model", "https://server.modal.host", TRAJECTORIES, env_kwargs={"backend": "live"}
    )
    monkeypatch.setattr(sys, "argv", episodes[1:])
    assert int(_flag(serve, "--max-num-seqs")) == eval_env.parse_args().max_workers == EPISODE_WORKERS


def test_extra_episode_flags_come_last_so_they_override_the_launchers(monkeypatch):
    extra = ["--max_tokens", "2048", "--temperature", "0.2"]
    command = build_episodes_command(
        ROWS, "org/model", "https://server.modal.host", TRAJECTORIES, env_kwargs={"backend": "live"}, extra_args=extra
    )
    assert command[-len(extra) :] == extra
    assert _flag(command, "--max_tokens") == str(TURN_MAX_TOKENS)
    monkeypatch.setattr(sys, "argv", command[1:])
    args = eval_env.parse_args()
    assert (args.max_tokens, args.temperature) == (2048, 0.2)
    assert args.save_trajectories == str(TRAJECTORIES)


def test_the_episodes_command_parses_under_eval_envs_own_parser(monkeypatch):
    command = build_episodes_command(
        ROWS, "org/model", "https://server.modal.host", TRAJECTORIES, env_kwargs={"backend": "live"}
    )
    assert command[:2] == ["python", EPISODES_SCRIPT]
    monkeypatch.setattr(sys, "argv", command[1:])
    args = eval_env.parse_args()
    assert args.env_type == "sparkpilot"
    assert args.dataset == str(ROWS)
    assert (args.prompt_field, args.id_field, args.group_by) == ("prompt", "spark_job_id", "job")
    assert args.context_fields == ["spark_job_id"]
    assert args.num_examples == 0
    assert json.loads(args.env_kwargs) == {"backend": "live"}
    assert args.base_url == "https://server.modal.host/v1"
    assert args.model == "org/model"
    assert args.max_tokens == TURN_MAX_TOKENS
    assert args.save_trajectories == str(TRAJECTORIES)


def _parsed(monkeypatch, extra=()):
    command = build_episodes_command(
        ROWS, "org/model", "https://server.modal.host", TRAJECTORIES, env_kwargs={"backend": "live"}
    )
    monkeypatch.setattr(sys, "argv", [*command[1:], *extra])
    return vars(eval_env.parse_args())


def test_flags_that_tune_the_episodes_pass_and_change_only_what_they_tune(monkeypatch):
    extra = ["--max_tokens", "2048", "--max_workers=2", "--temp", "0.2", "--top_p", "0.9", "--num_s", "2"]
    reject_rewiring_episode_flags(extra)
    launched, tuned = _parsed(monkeypatch), _parsed(monkeypatch, extra)
    assert {name for name in launched if launched[name] != tuned[name]} == {
        "max_tokens",
        "max_workers",
        "temperature",
        "top_p",
        "num_samples",
    }


_PASSED_FLAGS = [
    part
    for part in build_episodes_command(ROWS, "m", "https://s", TRAJECTORIES, env_kwargs={})
    if part.startswith("--") and part not in TUNABLE_EPISODE_FLAGS
]


@pytest.mark.parametrize("flag", [*_PASSED_FLAGS, "--trajectory_dir", "--api_key"])
def test_a_flag_the_run_is_wired_by_is_refused_with_its_value_apart_or_joined(flag):
    for extra in ([flag, "x"], [f"{flag}=x"], ["--temperature", "0.2", flag, "x"]):
        with pytest.raises(ValueError, match=rf"--episodes_args {flag}: the run is wired by .*{flag}"):
            reject_rewiring_episode_flags(extra)


def test_an_abbreviation_eval_envs_parser_expands_to_a_wired_flag_is_refused(monkeypatch):
    assert _parsed(monkeypatch, ["--save", "elsewhere.jsonl"])["save_trajectories"] == "elsewhere.jsonl"
    assert _parsed(monkeypatch, ["--ap", "key"])["api_key"] == "key"
    for abbreviation in ("--save", "--save=elsewhere.jsonl", "--ap", "--mo", "--env_k", "--traj"):
        with pytest.raises(ValueError, match=f"--episodes_args {abbreviation.partition('=')[0]}: "):
            reject_rewiring_episode_flags([abbreviation, "x"])


_SERVE_FLAGS = [
    part
    for part in build_serve_command("m", "m", 8000, max_model_len=32768, chat_template="/t/chat.jinja")
    if part.startswith("--") and part not in TUNABLE_SERVE_FLAGS
]


@pytest.mark.parametrize("flag", [*_SERVE_FLAGS, "--api-key", "--host"])
def test_a_flag_the_server_is_wired_by_is_refused_in_either_spelling_with_its_value_apart_or_joined(flag):
    for written in (flag, f"--{flag[2:].replace('-', '_')}"):
        for extra in ([written, "x"], [f"{written}=x"], ["--enforce-eager", written, "x"]):
            with pytest.raises(ValueError, match=rf"--serve_args {written}: the run is wired by .*{flag}"):
                reject_rewiring_serve_flags(extra)


def test_flags_that_tune_the_server_pass_and_a_prefix_of_a_wired_flag_is_refused():
    reject_rewiring_serve_flags(["--max-num-seqs", "8", "--max_num_seqs=8", "--gpu-memory-utilization", "0.85"])
    reject_rewiring_serve_flags(["--enforce-eager", "--trust-remote-code", "--max-num-batched-tokens", "8192"])
    for prefix in ("--served", "--chat_t", "--api", "--tool", "--po"):
        with pytest.raises(ValueError, match=f"--serve_args {prefix}: "):
            reject_rewiring_serve_flags([prefix, "x"])


@pytest.mark.parametrize(
    "given",
    [
        {},
        {"policy": "rules"},
        {"start": "any"},
        {"num_examples": 3},
        {"policy": "rules", "start": "any", "num_examples": 0},
    ],
)
def test_the_scripted_command_parses_under_its_parser_and_keeps_its_defaults_where_omitted(given):
    command = build_scripted_command(TRAJECTORIES, env_kwargs={"backend": "replay"}, **given)
    assert command[:2] == ["python", SCRIPTED_SCRIPT]
    args = vars(scripted_episodes.parse_args(command[2:]))
    defaults = vars(scripted_episodes.parse_args(["--save_trajectories", "x"]))
    for name in ("policy", "start", "num_examples"):
        assert (f"--{name}" in command) == (name in given), name
        assert args[name] == given.get(name, defaults[name]), name
    assert json.loads(args["env_kwargs"]) == {"backend": "replay"}
    assert args["save_trajectories"] == str(TRAJECTORIES)


def test_the_scripted_policies_and_starts_are_the_ones_the_scripted_command_plays():
    assert sorted(get_args(ScriptedPolicy)) == sorted(scripted_episodes.POLICY_TURNS)
    assert sorted(get_args(ScriptedStart)) == sorted(scripted_episodes.START_FILTERS)


@pytest.mark.parametrize(("flag", "value"), [("--policy", "model"), ("--start", "config")])
def test_the_scripted_command_refuses_a_policy_or_start_it_does_not_play(flag, value, capsys):
    with pytest.raises(SystemExit) as exited:
        scripted_episodes.parse_args([flag, value, "--save_trajectories", "x"])
    assert exited.value.code == 2
    assert f"argument {flag}: invalid choice: '{value}'" in capsys.readouterr().err


def test_the_acceptance_command_parses_under_its_parser():
    command = build_acceptance_command(TRAJECTORIES, REPORT)
    assert command[:2] == ["python", ACCEPTANCE_SCRIPT]
    args = acceptance.parse_args(command[2:])
    assert (args.trajectories, args.output_path) == (str(TRAJECTORIES), str(REPORT))


def test_each_command_runs_a_script_of_the_repository():
    for script in (EPISODES_SCRIPT, SCRIPTED_SCRIPT, ACCEPTANCE_SCRIPT):
        assert (REPO_ROOT / script).is_file(), script


def _row(job, fault="none", n=0):
    return {"spark_job_id": f"{job}|{fault}|r{n}", "job": job, "fault": fault}


def test_select_rows_takes_each_jobs_first_config_failures_in_file_order():
    rows = [
        _row("a", "kill_executors"),
        _row("b", n=0),
        _row("a", n=1),
        _row("b", n=1),
        _row("a", n=2),
        _row("b", n=2),
    ]
    assert select_rows(rows, 1) == [rows[1], rows[2]]
    assert select_rows(rows, 2) == [rows[1], rows[2], rows[3], rows[4]]


def test_select_rows_refuses_a_count_some_job_cannot_fill():
    rows = [_row("a"), _row("a", n=1), _row("b"), _row("c", "lose_shuffle_files")]
    with pytest.raises(ValueError, match=r"fewer rows that start from a config failure for b, c; pass a smaller"):
        select_rows(rows, 2)
    with pytest.raises(ValueError, match="at least one row of each job"):
        select_rows(rows, 0)


@pytest.mark.parametrize("column", ["job", "fault"])
def test_select_rows_refuses_a_row_that_names_no_job_or_fault(column):
    rows = [_row("a"), {key: value for key, value in _row("b").items() if key != column}]
    with pytest.raises(ValueError, match=rf"eval row 'b\|none\|r0' holds no {column}: pass a --commit"):
        select_rows(rows, 1)


def test_one_row_per_job_of_the_eval_rows_is_each_jobs_first_config_failure():
    rows = [json.loads(line) for line in (REPO_ROOT / EVAL_ROWS).read_text(encoding="utf-8").splitlines() if line]
    selected = select_rows(rows, 1)
    assert sorted(row["job"] for row in selected) == sorted({row["job"] for row in rows})
    for row in selected:
        assert row is next(other for other in rows if other["job"] == row["job"] and other["fault"] == "none")


def test_the_eval_rows_are_the_file_the_spark_service_ships():
    assert (REPO_ROOT / EVAL_ROWS).samefile(client.EVAL_PATH)


def test_the_pyspark_pin_is_the_release_every_replay_record_ran_on():
    releases = set()
    for path in client.REPLAY_PATHS:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            releases |= {json.loads(line)["env"]["spark_version"] for line in file if line.strip()}
    assert releases == {PYSPARK_VERSION}


def test_the_backends_are_the_spark_services():
    assert sorted(BACKENDS) == sorted(client.ReplaySparkToolsClient.BACKENDS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
