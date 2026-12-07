#!/usr/bin/env python
"""The commands and inputs of a SparkPilot end-to-end run as the Modal launcher builds them without Halo: each command
parses under the parser of the script it runs, the served rows are each job's first config failures, and the values
the launcher keeps apart from Halo match the ones Halo holds."""

import gzip
import json
import sys
from pathlib import PurePosixPath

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
    TURN_MAX_TOKENS,
    build_acceptance_command,
    build_episodes_command,
    build_scripted_command,
    build_serve_command,
    select_rows,
)
from tests.common.repo import REPO_ROOT

ROWS = PurePosixPath("/run/rows.jsonl")
TRAJECTORIES = PurePosixPath("/run/trajectories.jsonl")
REPORT = PurePosixPath("/run/report.json")


def _flag(command, name):
    return command[command.index(name) + 1]


def test_the_server_serves_the_model_by_name_with_nemotrons_parsers_and_a_template_only_when_given():
    command = build_serve_command("org/model", "served", 8000, max_model_len=32768)
    assert command[:3] == ["vllm", "serve", "org/model"]
    assert _flag(command, "--served-model-name") == "served"
    assert _flag(command, "--max-model-len") == "32768"
    assert _flag(command, "--port") == "8000"
    assert _flag(command, "--dtype") == "bfloat16"
    assert _flag(command, "--tool-call-parser") == "qwen3_coder"
    assert _flag(command, "--reasoning-parser") == "nemotron_v3"
    assert _flag(command, "--mamba-ssm-cache-dtype") == "float32"
    assert "--enable-auto-tool-choice" in command
    assert "--chat-template" not in command

    templated = build_serve_command("org/model", "served", 8000, max_model_len=32768, chat_template="/t/chat.jinja")
    assert _flag(templated, "--chat-template") == "/t/chat.jinja"
    assert [part for part in templated if part not in ("--chat-template", "/t/chat.jinja")] == command


def test_extra_server_flags_come_last_so_they_override_the_launchers():
    extra = ["--max-num-seqs", "8", "--gpu-memory-utilization", "0.8"]
    command = build_serve_command("org/model", "served", 8000, max_model_len=32768, extra_args=extra)
    assert command[-len(extra) :] == extra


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


@pytest.mark.parametrize("num_examples", [None, 3])
def test_the_scripted_command_parses_under_its_parser_and_keeps_its_default_when_omitted(monkeypatch, num_examples):
    command = build_scripted_command(TRAJECTORIES, env_kwargs={"backend": "replay"}, num_examples=num_examples)
    assert command[:2] == ["python", SCRIPTED_SCRIPT]
    assert ("--num_examples" in command) == (num_examples is not None)
    args = scripted_episodes.parse_args(command[2:])
    default = scripted_episodes.parse_args(["--save_trajectories", "x"]).num_examples
    assert args.num_examples == (default if num_examples is None else num_examples)
    assert json.loads(args.env_kwargs) == {"backend": "replay"}
    assert args.save_trajectories == str(TRAJECTORIES)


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
