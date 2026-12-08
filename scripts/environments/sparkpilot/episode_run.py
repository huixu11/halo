"""One end-to-end run of SparkPilot episodes, apart from Modal: the vLLM server's argument list, the command each
policy's episodes run under, refused flags laid over the server's or the served episodes' command that rewire the run,
the acceptance check that reads the episodes back, the eval rows a served policy plays, the scripted policies and the
rows they may start from, and the backends and PySpark release the Spark service runs on."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any, Literal

_SPARK_SERVICE_PACKAGE = "halo.environments.tasks.sparkpilot_service"
# The eval rows the Spark service package ships, by their path from the repository root.
EVAL_ROWS = PurePosixPath(*_SPARK_SERVICE_PACKAGE.split("."), "data", "sparkpilot_train.eval.jsonl")
# The Spark service's backends: a rerun runs the job on Spark, or returns a run recorded on real Spark.
BACKENDS = ("live", "replay")
# The release the replay table was recorded on, so a live rerun's time compares with the recorded best.
PYSPARK_VERSION = "4.1.4"
# A turn's generation cap. A request asking for more than the served context has left is refused, which ends the
# episode there, so the cap stays well under the context the server holds.
TURN_MAX_TOKENS = 4096
# Episodes in flight: the live backend runs one Spark job at a time, so more would only wait for it. The server holds
# only the sequences they can send, which keeps its per-sequence caches small beside about 60 GiB of weights on one
# 80 GB GPU.
EPISODE_WORKERS = 4
EPISODES_SCRIPT = "scripts/environments/inference/eval_env.py"
SCRIPTED_SCRIPT = "scripts/environments/sparkpilot/scripted_episodes.py"
ACCEPTANCE_SCRIPT = "scripts/environments/sparkpilot/acceptance.py"
# The flags the served policy's episodes command passes that a run may set again to tune its episodes.
TUNABLE_EPISODE_FLAGS = ("--max_tokens", "--max_workers")
# eval_env.py flags the command leaves out that would replace part of it: the trajectories output in place of
# --save_trajectories, and the server's key in place of $VLLM_API_KEY.
_REPLACING_EPISODE_FLAGS = ("--trajectory_dir", "--api_key")
# The flags the server's command passes that a run may set again to tune the server.
TUNABLE_SERVE_FLAGS = ("--max-num-seqs",)
# vllm serve flags the command leaves out that would replace part of it: the server's key in place of $VLLM_API_KEY,
# and the address it listens on, which the tunnel reaches.
_REPLACING_SERVE_FLAGS = ("--api-key", "--host")

# The scripted command's policies: rerun reruns the job unchanged, rules repairs its config by fixed rules.
ScriptedPolicy = Literal["rerun", "rules"]
# The rows the scripted command plays from: those that start from an injected fault, or any row.
ScriptedStart = Literal["fault", "any"]


def build_serve_command(
    model: str,
    served_name: str,
    port: int,
    *,
    max_model_len: int,
    chat_template: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """``vllm serve`` of ``model`` under ``served_name`` on ``port`` with the tool-call and reasoning parsers Nemotron
    3.5 writes for, ``chat_template`` (a path in the server's container) when given, and ``extra_args`` last, so a
    flag given there overrides the one before it. It holds no key: the server reads one from $VLLM_API_KEY."""
    command = [
        "vllm",
        "serve",
        model,
        "--served-model-name",
        served_name,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "nemotron_v3",
        # The dtype the model's config declares for its SSM state.
        "--mamba-ssm-cache-dtype",
        "float32",
        "--max-num-seqs",
        str(EPISODE_WORKERS),
        "--port",
        str(port),
    ]
    if chat_template is not None:
        command += ["--chat-template", chat_template]
    return [*command, *extra_args]


def build_episodes_command(
    rows: PurePosixPath,
    served_name: str,
    server_url: str,
    trajectories: PurePosixPath,
    *,
    env_kwargs: Mapping[str, Any],
    extra_args: Sequence[str] = (),
) -> list[str]:
    """The served policy's episodes: ``eval_env.py`` on every row of ``rows`` against the model ``served_name`` at
    ``server_url``, recording them in ``trajectories``, run from the repository root, with ``extra_args`` last, so a
    flag given there overrides the one before it. It carries no key: the command reads the server's from
    $VLLM_API_KEY."""
    return [
        "python",
        EPISODES_SCRIPT,
        "--env_type",
        "sparkpilot",
        "--dataset",
        str(rows),
        "--prompt_field",
        "prompt",
        "--context_fields",
        "spark_job_id",
        "--id_field",
        "spark_job_id",
        "--group_by",
        "job",
        "--num_examples",
        "0",
        "--env_kwargs",
        json.dumps(dict(env_kwargs)),
        "--base_url",
        f"{server_url}/v1",
        "--model",
        served_name,
        "--max_tokens",
        str(TURN_MAX_TOKENS),
        "--max_workers",
        str(EPISODE_WORKERS),
        "--save_trajectories",
        str(trajectories),
        *extra_args,
    ]


def _reject_rewiring(
    option: str, extra_args: Sequence[str], wired: set[str], tunes: str, *, fold_underscores: bool = False
) -> None:
    """Raises ValueError when ``extra_args``, the flags ``option`` lays over a command, name one of ``wired``, whole,
    as ``--flag=value`` or by a prefix a parser would expand to it, each ``_`` read as ``-`` when
    ``fold_underscores``. The refusal points at ``tunes``, what such flags may tune."""
    named = [part.partition("=")[0] for part in extra_args if part.startswith("--")]
    rewiring = [
        name
        for name in named
        if any(flag.startswith(name.replace("_", "-") if fold_underscores else name) for flag in wired)
    ]
    if rewiring:
        raise ValueError(
            f"{option} {', '.join(rewiring)}: the run is wired by {', '.join(sorted(wired))}, which the launcher "
            f"sets; pass only flags that tune {tunes}"
        )


def reject_rewiring_episode_flags(extra_args: Sequence[str]) -> None:
    """Raises ValueError when ``extra_args``, flags laid over the served policy's episodes command, name a flag the
    run is wired by, whole, as ``--flag=value`` or by a prefix argparse would expand to it: every flag the command
    passes but TUNABLE_EPISODE_FLAGS, and the ones that would replace part of it."""
    passed = build_episodes_command(PurePosixPath(), "", "", PurePosixPath(), env_kwargs={})
    wired = {part for part in passed if part.startswith("--")} - set(TUNABLE_EPISODE_FLAGS)
    _reject_rewiring(
        "--episodes_args",
        extra_args,
        wired | set(_REPLACING_EPISODE_FLAGS),
        "the episodes, such as --temperature or --max_tokens",
    )


def reject_rewiring_serve_flags(extra_args: Sequence[str]) -> None:
    """Raises ValueError when ``extra_args``, flags laid over the server's command, name a flag the run is wired by,
    whole, as ``--flag=value``, by a prefix that would expand to it or with ``_`` for ``-``, which vLLM's parser reads
    alike: every flag the command passes, a chat template's included, but TUNABLE_SERVE_FLAGS, and the ones that would
    replace part of it."""
    passed = build_serve_command("", "", 0, max_model_len=0, chat_template="")
    wired = {part for part in passed if part.startswith("--")} - set(TUNABLE_SERVE_FLAGS)
    _reject_rewiring(
        "--serve_args",
        extra_args,
        wired | set(_REPLACING_SERVE_FLAGS),
        "the server, such as --gpu-memory-utilization or --max-num-seqs",
        fold_underscores=True,
    )


def build_scripted_command(
    trajectories: PurePosixPath,
    *,
    env_kwargs: Mapping[str, Any],
    policy: ScriptedPolicy | None = None,
    start: ScriptedStart | None = None,
    num_examples: int | None = None,
) -> list[str]:
    """The scripted ``policy``'s episodes on the first ``num_examples`` eval rows that ``start`` admits, or every one
    at ``num_examples`` 0, recorded in ``trajectories``, run from the repository root. An omitted ``policy``,
    ``start`` or ``num_examples`` keeps the command's default."""
    command = ["python", SCRIPTED_SCRIPT, "--env_kwargs", json.dumps(dict(env_kwargs))]
    for flag, value in (("--policy", policy), ("--start", start), ("--num_examples", num_examples)):
        if value is not None:
            command += [flag, str(value)]
    return [*command, "--save_trajectories", str(trajectories)]


def build_acceptance_command(trajectories: PurePosixPath, report: PurePosixPath) -> list[str]:
    """The acceptance check of ``trajectories``, writing its report to ``report``, run from the repository root."""
    return ["python", ACCEPTANCE_SCRIPT, "--trajectories", str(trajectories), "--output_path", str(report)]


def select_rows(rows: Iterable[Mapping[str, Any]], per_job: int) -> list[Mapping[str, Any]]:
    """The first ``per_job`` rows of each job in file order, among those that start from a config failure (``fault``
    none): a plain rerun fixes an injected fault, so only these ask the policy for a fix. Raises ValueError unless
    ``per_job`` is positive, every row names its job and fault, and every job of ``rows`` has that many."""
    if per_job < 1:
        raise ValueError(f"--rows_per_job {per_job}: a run plays at least one row of each job")
    taken: dict[str, int] = {}
    selected = []
    for row in rows:
        if missing := [column for column in ("job", "fault") if column not in row]:
            raise ValueError(
                f"eval row {row.get('spark_job_id')!r} holds no {', '.join(missing)}: pass a --commit whose eval rows "
                f"name each row's job and fault"
            )
        count = taken.setdefault(row["job"], 0)
        if row["fault"] == "none" and count < per_job:
            taken[row["job"]] = count + 1
            selected.append(row)
    if short := sorted(job for job, count in taken.items() if count < per_job):
        raise ValueError(
            f"--rows_per_job {per_job}: the eval rows hold fewer rows that start from a config failure for "
            f"{', '.join(short)}; pass a smaller --rows_per_job"
        )
    return selected
