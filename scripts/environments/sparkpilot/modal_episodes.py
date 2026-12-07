"""SparkPilot end to end on Modal: a policy plays episodes against the Spark service, and the acceptance check reads
them back. Under ``--policy served`` a GPU Sandbox serves the model with vLLM behind a Modal tunnel and ``eval_env.py``
plays it; under ``--policy scripted`` ``scripted_episodes.py`` plays without a model. Episodes and check run in a CPU
container of the Halo image with Java 17 and PySpark added, from a `git archive` of one commit. Usage, from the
repository root:

    modal run -m scripts.environments.sparkpilot.modal_episodes --policy served --model <hub id> \\
        [--chat_template <path in the commit>] [--rows_per_job <n>] [--server_minutes <n>] \\
        [--serve_args "<vllm serve flags>"] [--episodes_args "<eval_env.py flags>"] [--backend live|replay] \\
        --output_dir <dir>
    modal run -m scripts.environments.sparkpilot.modal_episodes --policy scripted [--num_examples <n>] \\
        [--backend live|replay] --output_dir <dir>

writes trajectories.jsonl, report.json and run.json to the output directory and exits 1 when no episode closed the
loop."""

from __future__ import annotations

import argparse
import collections
import importlib.metadata
import json
import os
import secrets
import shlex
import subprocess
import tempfile
import threading
import time
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import modal

from scripts.environments.sparkpilot.episode_run import (
    ACCEPTANCE_SCRIPT,
    BACKENDS,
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
from scripts.environments.sparkpilot.repository import (
    WORKSPACE,
    build_snapshot,
    build_workspace_env,
    read_committed_file,
    reject_missing_scripts,
    reject_output_dir,
    resolve_commit,
    unpack_snapshot,
)

# The episodes need no GPU, so the Blackwell image runs them on a CPU-only container.
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# The Java release the replay table was recorded on, which a live rerun's PySpark runs on.
JAVA_PACKAGE = "openjdk-17-jre-headless"
DEFAULT_GPU = "H100"
DEFAULT_MAX_MODEL_LEN = 32768
DEFAULT_ROWS_PER_JOB = 1
DEFAULT_SERVER_MINUTES = 45
PORT = 8000
# A cold start pulls the vLLM image and the weights before vLLM loads the model and captures its graphs.
SERVER_STARTUP_TIMEOUT_S = 30 * 60
EPISODES_TIMEOUT_S = 60 * 60
# Beyond the episodes' own time limit: unpacking the commit, the acceptance check and returning the results.
CONTAINER_OVERHEAD_S = 120
LOG_TAIL_LINES = 80
HF_CACHE_VOLUME = "sparkpilot-hf-cache"
HF_CACHE_MOUNT = PurePosixPath("/hf-cache")
# Where the server's container holds the chat template a run ships.
CHAT_TEMPLATE_PATH = PurePosixPath("/sparkpilot/chat_template.jinja")
# Where the episodes container keeps a run's rows and results, apart from the workspace the commit replaces.
RUN_DIR = PurePosixPath("/sparkpilot-run")
ROWS_FILE = "rows.jsonl"
TRAJECTORIES_FILE = "trajectories.jsonl"
REPORT_FILE = "report.json"
RUN_FILE = "run.json"

# Image Builder 2025.06 keeps Modal's runtime apart from each image's Python packages (human-docs/modal.md).
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

episodes_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .apt_install(JAVA_PACKAGE)
    .uv_pip_install(f"pyspark=={PYSPARK_VERSION}")
    .add_local_python_source("scripts.environments.sparkpilot")
)
# A Sandbox runs the server as `docker run` would, with no Modal Python in the container: the image's PYTHONPATH puts
# its own sitecustomize ahead of the one a Modal function needs to import its dependencies.
vllm_image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
hf_cache = modal.Volume.from_name(HF_CACHE_VOLUME, create_if_missing=True, version=2)
# A container imports only the package episodes_image adds; the episodes themselves run from the commit's snapshot.
app = modal.App("sparkpilot-episodes", include_source=False)


@app.function(image=episodes_image, cpu=4.0, memory=12 * 1024, timeout=EPISODES_TIMEOUT_S + CONTAINER_OVERHEAD_S)
def run_episodes(snapshot: bytes, command: list[str], rows: bytes | None, api_key: str | None) -> dict[str, Any]:
    """Runs the episodes ``command`` and then the acceptance check from the commit in the gzipped tar ``snapshot``,
    unpacked over an emptied workspace, with ``rows`` as the run's rows file when given and ``api_key`` as the
    server's key. Returns the trajectories, the report, the check's exit code and the Java and PySpark releases the
    container holds; raises when the episodes command fails or the check writes no report."""
    java = subprocess.run(["java", "-version"], capture_output=True, text=True, check=True).stderr.splitlines()[0]
    unpack_snapshot(snapshot, WORKSPACE)
    run_dir = Path(RUN_DIR)
    run_dir.mkdir(parents=True, exist_ok=True)
    if rows is not None:
        (run_dir / ROWS_FILE).write_bytes(rows)
    env = build_workspace_env(WORKSPACE) | ({} if api_key is None else {"VLLM_API_KEY": api_key})
    # Its output streams to `modal run`, which prints it as the episodes go.
    episodes = subprocess.run(command, cwd=WORKSPACE, env=env, timeout=EPISODES_TIMEOUT_S)
    if episodes.returncode != 0:
        raise RuntimeError(f"{shlex.join(command)} exited with {episodes.returncode}; its output is above")
    acceptance_command = build_acceptance_command(RUN_DIR / TRAJECTORIES_FILE, RUN_DIR / REPORT_FILE)
    acceptance = subprocess.run(acceptance_command, cwd=WORKSPACE, env=env, capture_output=True, text=True)
    if not (run_dir / REPORT_FILE).exists():
        output = "\n".join((acceptance.stderr + acceptance.stdout).splitlines()[-LOG_TAIL_LINES:])
        raise RuntimeError(f"{shlex.join(acceptance_command)} exited with {acceptance.returncode}:\n{output}")
    return {
        "trajectories": (run_dir / TRAJECTORIES_FILE).read_text(encoding="utf-8"),
        "report": json.loads((run_dir / REPORT_FILE).read_text(encoding="utf-8")),
        "verdict": acceptance.returncode,
        "java_version": java,
        "pyspark_version": importlib.metadata.version("pyspark"),
    }


def _keep_tail(stream: Iterable[str], tail: collections.deque[str], api_key: str) -> None:
    """Reads one of the server's output streams to its end, keeping the last LOG_TAIL_LINES lines of the server's
    output in ``tail`` with ``api_key`` masked."""
    for line in stream:
        tail.append(line.rstrip("\n").replace(api_key, "<api key>"))


def _wait_until_healthy(
    server: modal.Sandbox, url: str, readers: list[threading.Thread], tail: collections.deque[str]
) -> None:
    """Returns once the server answers ``url``/health; raises with the tail of its output when it exits first or is
    still not healthy SERVER_STARTUP_TIMEOUT_S after it was created."""
    deadline = time.monotonic() + SERVER_STARTUP_TIMEOUT_S
    while server.poll() is None and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=10):
                return
        except OSError:
            time.sleep(5)
    if server.poll() is None:
        raise RuntimeError(f"the vLLM server was not healthy after {SERVER_STARTUP_TIMEOUT_S} s:\n" + "\n".join(tail))
    for reader in readers:
        reader.join(timeout=30)
    raise RuntimeError(f"the vLLM server exited with {server.returncode} before it was healthy:\n" + "\n".join(tail))


def _play_served(
    options: argparse.Namespace,
    snapshot: bytes,
    rows: list[Mapping[str, Any]],
    template: bytes | None,
    env_kwargs: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Serves ``options.model`` on a GPU Sandbox, with ``template`` as its chat template when given, and plays
    ``rows`` against it. Returns what ``run_episodes`` returns and the fields this policy adds to the run record; the
    Sandbox is terminated however the run ends."""
    gpu = DEFAULT_GPU if options.gpu is None else options.gpu
    max_model_len = DEFAULT_MAX_MODEL_LEN if options.max_model_len is None else options.max_model_len
    server_minutes = DEFAULT_SERVER_MINUTES if options.server_minutes is None else options.server_minutes
    # Split before the server starts, so a malformed string costs no GPU time.
    episodes_args = shlex.split(options.episodes_args or "")
    # A fresh key per run, which only the server and the episodes command ever hold.
    api_key = secrets.token_urlsafe(32)
    print(
        f"{options.model} on one {gpu} for at most {server_minutes} minutes, {len(rows)} rows on the "
        f"{options.backend} backend",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as scratch:
        image, chat_template = vllm_image, None
        if template is not None:
            local_template = Path(scratch) / CHAT_TEMPLATE_PATH.name
            local_template.write_bytes(template)
            image = vllm_image.add_local_file(local_template, CHAT_TEMPLATE_PATH.as_posix(), copy=True)
            chat_template = CHAT_TEMPLATE_PATH.as_posix()
        serve_command = build_serve_command(
            options.model,
            options.model,
            PORT,
            max_model_len=max_model_len,
            chat_template=chat_template,
            extra_args=shlex.split(options.serve_args or ""),
        )
        server = modal.Sandbox.create(
            *serve_command,
            app=app,
            image=image,
            gpu=gpu,
            volumes={HF_CACHE_MOUNT.as_posix(): hf_cache},
            # The image turns development mode on, whose routes take no key, and the tunnel is public.
            env={"HF_HOME": HF_CACHE_MOUNT.as_posix(), "VLLM_API_KEY": api_key, "VLLM_SERVER_DEV_MODE": "0"},
            encrypted_ports=[PORT],
            # Start-up and episodes together: Modal stops the GPU then, even when this process has died.
            timeout=server_minutes * 60,
        )
        created = time.monotonic()
        try:
            tail: collections.deque[str] = collections.deque(maxlen=LOG_TAIL_LINES)
            # `modal run` prints the server's output itself: a GPU Sandbox runs on Modal's V1 Sandbox backend, whose
            # output joins the app's log stream. These threads read it again only for the tail a failed start's error
            # carries.
            readers = [
                threading.Thread(target=_keep_tail, args=(stream, tail, api_key), daemon=True)
                for stream in (server.stdout, server.stderr)
            ]
            for reader in readers:
                reader.start()
            url = server.tunnels(timeout=SERVER_STARTUP_TIMEOUT_S)[PORT].url
            _wait_until_healthy(server, url, readers, tail)
            startup_seconds = time.monotonic() - created
            command = build_episodes_command(
                RUN_DIR / ROWS_FILE,
                options.model,
                url,
                RUN_DIR / TRAJECTORIES_FILE,
                env_kwargs=env_kwargs,
                extra_args=episodes_args,
            )
            rows_file = "".join(f"{json.dumps(row)}\n" for row in rows).encode("utf-8")
            started = time.monotonic()
            result = run_episodes.remote(snapshot, command, rows_file, api_key)
            episodes_seconds = time.monotonic() - started
        finally:
            server.terminate()
    played = {
        "serve_command": serve_command,
        "server_image": VLLM_IMAGE,
        "gpu": gpu,
        "server_minutes": server_minutes,
        "server_startup_seconds": round(startup_seconds, 1),
        "episodes_command": command,
        "episodes_seconds": round(episodes_seconds, 1),
        "spark_job_ids": [row["spark_job_id"] for row in rows],
    }
    return result, played


def _build_parser() -> tuple[argparse.ArgumentParser, dict[str, list[argparse.Action]]]:
    """The launcher's parser, and the flags only one policy takes, by policy."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--policy",
        choices=("served", "scripted"),
        required=True,
        help="served: a model vLLM serves plays the episodes; scripted: a script plays them with no model.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help=f"A directory outside the repository, holding none of {TRAJECTORIES_FILE}, {REPORT_FILE} and "
        f"{RUN_FILE} yet, to write them to.",
    )
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default="live",
        help="The Spark service's backend: live runs Spark on every rerun, replay returns a run recorded on real "
        "Spark (default: %(default)s).",
    )
    parser.add_argument("--commit", default="HEAD", help="Commit whose code runs the episodes (default: %(default)s).")
    served = parser.add_argument_group("--policy served")
    scripted = parser.add_argument_group("--policy scripted")
    flags = {
        "served": [
            served.add_argument("--model", help="The model's Hub id, which is also its served name."),
            served.add_argument(
                "--chat_template",
                help="A chat template the commit holds, by its path from the repository root, for a model that "
                "ships none.",
            ),
            served.add_argument("--gpu", help=f"The server's Modal GPU (default: {DEFAULT_GPU})."),
            served.add_argument(
                "--max_model_len",
                type=int,
                help=f"The served context in tokens, above the {TURN_MAX_TOKENS} each turn may generate (default: "
                f"{DEFAULT_MAX_MODEL_LEN}).",
            ),
            served.add_argument(
                "--server_minutes",
                type=int,
                help=f"Minutes the GPU server lives, start-up and episodes together, before Modal stops it "
                f"(default: {DEFAULT_SERVER_MINUTES}).",
            ),
            served.add_argument(
                "--serve_args",
                help="More vllm serve flags as one string, after the launcher's own, so one given here overrides "
                "the launcher's.",
            ),
            served.add_argument(
                "--episodes_args",
                help="More eval_env.py flags as one string, after the launcher's own, so one given here overrides "
                "the launcher's.",
            ),
            served.add_argument(
                "--rows_per_job",
                type=int,
                help=f"Eval rows played per job, the first that start from a config failure (default: "
                f"{DEFAULT_ROWS_PER_JOB}).",
            ),
        ],
        "scripted": [
            scripted.add_argument(
                "--num_examples",
                type=int,
                help="Eval rows played, the first that start from an injected fault (default: the scripted "
                "command's own).",
            ),
        ],
    }
    return parser, flags


@app.local_entrypoint()
def main(*arguments: str) -> None:
    parser, flags = _build_parser()
    options = parser.parse_args(arguments)
    rows = template = None
    try:
        if foreign := [
            action.option_strings[0]
            for policy, actions in flags.items()
            if policy != options.policy
            for action in actions
            if getattr(options, action.dest) is not None
        ]:
            raise ValueError(f"{', '.join(foreign)}: not a flag of --policy {options.policy}")
        commit = resolve_commit(options.commit)
        episodes_script = EPISODES_SCRIPT if options.policy == "served" else SCRIPTED_SCRIPT
        reject_missing_scripts(commit, [episodes_script, ACCEPTANCE_SCRIPT])
        reject_output_dir(
            options.output_dir, [options.output_dir / name for name in (TRAJECTORIES_FILE, REPORT_FILE, RUN_FILE)]
        )
        if options.policy == "served":
            if options.model is None:
                raise ValueError("--policy served needs --model, the Hub id of the model to serve")
            if options.max_model_len is not None and options.max_model_len <= TURN_MAX_TOKENS:
                raise ValueError(
                    f"--max_model_len {options.max_model_len}: a turn may generate {TURN_MAX_TOKENS} tokens, so the "
                    f"served context must hold more"
                )
            if options.server_minutes is not None and options.server_minutes < 1:
                raise ValueError(
                    f"--server_minutes {options.server_minutes}: the server lives a positive number of minutes"
                )
            eval_rows = read_committed_file(commit, EVAL_ROWS.as_posix()).decode("utf-8")
            per_job = DEFAULT_ROWS_PER_JOB if options.rows_per_job is None else options.rows_per_job
            rows = select_rows([json.loads(line) for line in eval_rows.splitlines() if line.strip()], per_job)
            if options.chat_template is not None:
                template = read_committed_file(commit, options.chat_template)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    snapshot = build_snapshot(commit)
    env_kwargs = {"backend": options.backend}
    options.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"commit {commit}: {options.policy} episodes", flush=True)
    if options.policy == "served":
        result, played = _play_served(options, snapshot, rows, template, env_kwargs)
    else:
        command = build_scripted_command(
            RUN_DIR / TRAJECTORIES_FILE, env_kwargs=env_kwargs, num_examples=options.num_examples
        )
        result = run_episodes.remote(snapshot, command, None, None)
        played = {
            "episodes_command": command,
            "spark_job_ids": [episode["id"] for episode in result["report"]["episodes"]],
        }
    run = {
        "commit": commit,
        "policy": options.policy,
        "model": options.model,
        "chat_template": options.chat_template,
        "backend": options.backend,
        "episodes_image": {"base": HALO_IMAGE, "apt": [JAVA_PACKAGE], "pip": [f"pyspark=={PYSPARK_VERSION}"]},
        "java_version": result["java_version"],
        "pyspark_version": result["pyspark_version"],
        **played,
    }
    # Created exclusively, so a result another run wrote there since the check above is never overwritten.
    for name, text in (
        (TRAJECTORIES_FILE, result["trajectories"]),
        (REPORT_FILE, f"{json.dumps(result['report'], indent=2)}\n"),
        (RUN_FILE, f"{json.dumps(run, indent=2)}\n"),
    ):
        with (options.output_dir / name).open("xb") as file:
            file.write(text.encode("utf-8"))
    print(json.dumps(result["report"], indent=2), flush=True)
    print(f"trajectories, report and run record in {options.output_dir}", flush=True)
    if result["verdict"] != 0:
        raise SystemExit(result["verdict"])
