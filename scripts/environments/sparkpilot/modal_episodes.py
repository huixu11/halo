"""SparkPilot end to end on Modal: a policy plays episodes against the Spark service, and the acceptance check reads
them back. Under ``--policy served`` a GPU Sandbox serves the model with vLLM behind a Modal tunnel and ``eval_env.py``
plays it; under ``--policy scripted`` ``scripted_episodes.py`` plays without a model. Episodes and check run in a CPU
container of the Halo image with Java 17 and PySpark added, from one commit's files as the commit stores them. Usage,
from the repository root:

    modal run -m scripts.environments.sparkpilot.modal_episodes --policy served --model <hub id or path> \\
        [--model_volume <modal volume>] [--chat_template <path in the commit>] [--hf_secret <modal secret>] \\
        [--dataset <jsonl>] [--rows_per_job <n>] [--server_minutes <n>] [--serve_args "<vllm serve flags>"] \\
        [--episodes_args "<eval_env.py flags>"] [--backend live|replay [--replay_seed <n>]] --output_dir <dir>
    modal run -m scripts.environments.sparkpilot.modal_episodes --policy scripted [--scripted_policy rerun|rules] \\
        [--dataset <jsonl>] [[--start fault|any] [--num_examples <n>] | --rows_per_job <n>] [--scripted_minutes <n>] \\
        [--backend live|replay [--replay_seed <n>]] --output_dir <dir>

claims run.json in the output directory once its own checks pass and, under --policy served, the episodes command
parses, before the server starts or an episode runs; a --num_examples the scripted rows cannot fill, or a --gpu or
--hf_secret name Modal refuses, fails only after the claim. It writes trajectories.jsonl, report.json and the finished
run.json there, and exits non-zero when the check wrote no report, the server died before the episodes ended, or no
episode closed the loop."""

from __future__ import annotations

import argparse
import collections
import contextlib
import functools
import hashlib
import http.client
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
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, get_args

import modal

from scripts.environments.sparkpilot.episode_run import (
    ACCEPTANCE_SCRIPT,
    BACKENDS,
    EPISODES_SCRIPT,
    EVAL_ROWS,
    JAVA_PACKAGE,
    PYSPARK_VERSION,
    REPORT_FILE,
    RUN_FILE,
    SCRIPTED_SCRIPT,
    TRAJECTORIES_FILE,
    TURN_MAX_TOKENS,
    ScriptedPolicy,
    ScriptedStart,
    build_acceptance_command,
    build_episodes_command,
    build_scripted_command,
    build_serve_command,
    parse_rows,
    reject_rewiring_episode_flags,
    reject_rewiring_serve_flags,
    reject_unservable_checkpoint,
    resolve_served_model,
    resolve_volume_path,
    select_rows,
)
from scripts.environments.sparkpilot.repository import (
    WORKSPACE,
    build_snapshot,
    build_workspace_env,
    read_committed_file,
    reject_changed_files,
    reject_missing_scripts,
    reject_output_dir,
    resolve_commit,
    unpack_snapshot,
)

# The episodes need no GPU, so the Blackwell image runs them on a CPU-only container.
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# This launcher's package, which Modal ships from the working tree.
PACKAGE = "scripts.environments.sparkpilot"
DEFAULT_GPU = "H100"
DEFAULT_MAX_MODEL_LEN = 32768
DEFAULT_ROWS_PER_JOB = 1
DEFAULT_SERVER_MINUTES = 45
# The longest a server may live, start-up and episodes together.
MAX_SERVER_MINUTES = 240
PORT = 8000
# A cold start pulls the vLLM image and the weights before vLLM loads the model and captures its graphs.
SERVER_STARTUP_TIMEOUT_S = 30 * 60
# The scripted episodes' time limit unless --scripted_minutes sets another: no server's life bounds them.
DEFAULT_SCRIPTED_MINUTES = 60
# The longest the scripted episodes may run. With MAX_SERVER_MINUTES it bounds the episodes container's time.
MAX_SCRIPTED_MINUTES = 240
# Beyond the episodes' own time limit: unpacking the commit, the acceptance check and returning the results.
CONTAINER_OVERHEAD_S = 120
# The shortest life that outlasts what the episodes' container spends around them.
MIN_SERVER_MINUTES = CONTAINER_OVERHEAD_S // 60 + 1
# Unpacking the commit and importing eval_env.py to parse the episodes command.
PARSE_TIMEOUT_S = 10 * 60
LOG_TAIL_LINES = 80
HF_CACHE_VOLUME = "sparkpilot-hf-cache"
HF_CACHE_MOUNT = PurePosixPath("/hf-cache")
# Where the server's container mounts, read-only, the Modal Volume --model_volume names.
MODEL_VOLUME_MOUNT = PurePosixPath("/model-volume")
# Where the server's container holds the chat template a run ships.
CHAT_TEMPLATE_PATH = PurePosixPath("/sparkpilot/chat_template.jinja")
# Where the episodes container keeps a run's rows and results, apart from the workspace the commit replaces.
RUN_DIR = PurePosixPath("/sparkpilot-run")
ROWS_FILE = "rows.jsonl"
# Runs the parse_args of the script after it on the arguments after that, its module loaded under a run name of its
# own so the script's entry guard runs nothing else; a parse that exits, -h included, exits non-zero.
_PARSE_ONLY = (
    "import runpy, sys\n"
    "sys.argv = sys.argv[1:]\n"
    "try:\n"
    "    runpy.run_path(sys.argv[0], run_name='parse_only')['parse_args']()\n"
    "except SystemExit as exit_:\n"
    "    sys.exit(exit_.code or 2)\n"
)

# Image Builder 2025.06 keeps Modal's runtime apart from each image's Python packages (human-docs/modal.md).
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

episodes_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .apt_install(JAVA_PACKAGE)
    .uv_pip_install(f"pyspark=={PYSPARK_VERSION}")
    .add_local_python_source(PACKAGE)
)
# A Sandbox runs the server as `docker run` would, with no Modal Python in the container: the image's PYTHONPATH puts
# its own sitecustomize ahead of the one a Modal function needs to import its dependencies.
vllm_image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
hf_cache = modal.Volume.from_name(HF_CACHE_VOLUME, create_if_missing=True, version=2)
# A container imports only the package episodes_image adds; the episodes themselves run from the commit's snapshot.
app = modal.App("sparkpilot-episodes", include_source=False)


@app.function(image=episodes_image, cpu=1.0, memory=4 * 1024, timeout=PARSE_TIMEOUT_S)
def find_episodes_refusal(snapshot: bytes, command: list[str]) -> str | None:
    """The refusal of the episodes ``command`` by its script's own parser, from the commit in the gzipped tar
    ``snapshot`` unpacked over an emptied workspace, or None when the command parses."""
    unpack_snapshot(snapshot, WORKSPACE)
    python, script, *arguments = command
    parsed = subprocess.run(
        [python, "-c", _PARSE_ONLY, script, *arguments],
        cwd=WORKSPACE,
        env=build_workspace_env(WORKSPACE),
        capture_output=True,
        text=True,
    )
    if parsed.returncode == 0:
        return None
    return "\n".join((parsed.stderr + parsed.stdout).splitlines()[-LOG_TAIL_LINES:])


@app.function(
    image=episodes_image,
    cpu=4.0,
    memory=12 * 1024,
    timeout=max(MAX_SERVER_MINUTES, MAX_SCRIPTED_MINUTES) * 60 + CONTAINER_OVERHEAD_S,
)
def run_episodes(
    snapshot: bytes, command: list[str], rows: bytes | None, api_key: str | None, timeout_s: float
) -> dict[str, Any]:
    """Runs the episodes ``command`` for at most ``timeout_s`` seconds and then the acceptance check from the commit in
    the gzipped tar ``snapshot``, unpacked over an emptied workspace, with ``rows`` as the run's rows file when given
    and ``api_key`` as the server's key. Returns the trajectories, the report or, when the check wrote none, the tail of
    its output, the check's exit code and the Java and PySpark releases the container holds; raises when the episodes
    command fails or runs past ``timeout_s``."""
    java = subprocess.run(["java", "-version"], capture_output=True, text=True, check=True).stderr.splitlines()[0]
    unpack_snapshot(snapshot, WORKSPACE)
    run_dir = Path(RUN_DIR)
    run_dir.mkdir(parents=True, exist_ok=True)
    if rows is not None:
        (run_dir / ROWS_FILE).write_bytes(rows)
    env = build_workspace_env(WORKSPACE) | ({} if api_key is None else {"VLLM_API_KEY": api_key})
    try:
        # Its output streams to `modal run`, which prints it as the episodes go.
        episodes = subprocess.run(command, cwd=WORKSPACE, env=env, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"{shlex.join(command)} ran past its {timeout_s:.0f} s and was stopped. It writes its trajectories only "
            f"once every episode finished, so the run keeps none: raise --server_minutes or lower --rows_per_job "
            f"(--policy served); raise --scripted_minutes or play fewer rows with a positive --num_examples or a "
            f"lower --rows_per_job (--policy scripted)"
        ) from None
    if episodes.returncode != 0:
        raise RuntimeError(f"{shlex.join(command)} exited with {episodes.returncode}; its output is above")
    acceptance_command = build_acceptance_command(RUN_DIR / TRAJECTORIES_FILE, RUN_DIR / REPORT_FILE)
    acceptance = subprocess.run(acceptance_command, cwd=WORKSPACE, env=env, capture_output=True, text=True)
    reported = (run_dir / REPORT_FILE).exists()
    acceptance_error = None
    if not reported:
        output = "\n".join((acceptance.stderr + acceptance.stdout).splitlines()[-LOG_TAIL_LINES:])
        acceptance_error = f"{shlex.join(acceptance_command)} exited with {acceptance.returncode}:\n{output}"
    return {
        "trajectories": (run_dir / TRAJECTORIES_FILE).read_text(encoding="utf-8"),
        "report": json.loads((run_dir / REPORT_FILE).read_text(encoding="utf-8")) if reported else None,
        "acceptance_error": acceptance_error,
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
    server: modal.Sandbox,
    created: float,
    server_minutes: int,
    readers: list[threading.Thread],
    tail: collections.deque[str],
) -> str:
    """The server's URL once it answers there on /health. Raises with the tail of its output when it exits first, or
    is still not healthy SERVER_STARTUP_TIMEOUT_S after ``created``, the monotonic time it was created at, or at the end
    of its life, ``server_minutes`` after that, whichever comes first."""
    life_end = created + server_minutes * 60
    deadline = min(created + SERVER_STARTUP_TIMEOUT_S, life_end)
    url = server.tunnels(timeout=int(deadline - time.monotonic()))[PORT].url
    while server.poll() is None and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=10):
                return url
        except (OSError, http.client.HTTPException):
            time.sleep(5)
    # Modal stops the server when its life ends, so an exit by then is no crash of its own.
    if time.monotonic() >= life_end:
        raise RuntimeError(
            f"the vLLM server was not healthy by the end of its --server_minutes {server_minutes}, when Modal stops "
            f"it: raise --server_minutes:\n" + "\n".join(tail)
        )
    if server.poll() is None:
        raise RuntimeError(f"the vLLM server was not healthy after {SERVER_STARTUP_TIMEOUT_S} s:\n" + "\n".join(tail))
    for reader in readers:
        reader.join(timeout=30)
    raise RuntimeError(f"the vLLM server exited with {server.returncode} before it was healthy:\n" + "\n".join(tail))


def _build_rows_file(rows: Iterable[Mapping[str, Any]]) -> bytes:
    """``rows`` as the JSONL rows file the episodes command reads at RUN_DIR / ROWS_FILE."""
    return "".join(f"{json.dumps(row)}\n" for row in rows).encode("utf-8")


def _play_served(
    options: argparse.Namespace,
    model_path: str,
    served_name: str,
    snapshot: bytes,
    rows: list[Mapping[str, Any]],
    template: bytes | None,
    serve_args: list[str],
    build_command: Callable[[str], list[str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Serves ``model_path`` under ``served_name`` on a GPU Sandbox, with the Volume ``options.model_volume`` names
    mounted read-only when it names one, ``template`` as its chat template when given and ``serve_args`` after the
    launcher's flags, and plays ``rows`` against it with the episodes command ``build_command`` builds for the server's
    URL. Returns what ``run_episodes`` returns and the fields this policy adds to the run record, among them the
    server's exit code when it had exited by the time the episodes returned, None when it had not or the Sandbox could
    not tell; the Sandbox is terminated however the run ends."""
    gpu = DEFAULT_GPU if options.gpu is None else options.gpu
    max_model_len = DEFAULT_MAX_MODEL_LEN if options.max_model_len is None else options.max_model_len
    server_minutes = DEFAULT_SERVER_MINUTES if options.server_minutes is None else options.server_minutes
    volumes = {HF_CACHE_MOUNT.as_posix(): hf_cache}
    if options.model_volume is not None:
        model_volume = modal.Volume.from_name(options.model_volume)
        volumes[MODEL_VOLUME_MOUNT.as_posix()] = model_volume.with_mount_options(read_only=True)
    # A fresh key per run, which only the server and the episodes command ever hold.
    api_key = secrets.token_urlsafe(32)
    print(
        f"{served_name} on one {gpu} for at most {server_minutes} minutes, {len(rows)} rows on the "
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
            model_path,
            served_name,
            PORT,
            max_model_len=max_model_len,
            chat_template=chat_template,
            extra_args=serve_args,
        )
        # Read before the call that creates the server: Modal counts its life from a moment after, so the launcher's
        # count of that life ends no later than Modal's.
        created = time.monotonic()
        server = modal.Sandbox.create(
            *serve_command,
            app=app,
            image=image,
            gpu=gpu,
            volumes=volumes,
            # The image turns development mode on, whose routes take no key, and the tunnel is public.
            env={"HF_HOME": HF_CACHE_MOUNT.as_posix(), "VLLM_API_KEY": api_key, "VLLM_SERVER_DEV_MODE": "0"},
            secrets=[] if options.hf_secret is None else [modal.Secret.from_name(options.hf_secret)],
            encrypted_ports=[PORT],
            # Start-up and episodes together: Modal stops the GPU then, even when this process has died.
            timeout=server_minutes * 60,
        )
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
            url = _wait_until_healthy(server, created, server_minutes, readers, tail)
            startup_seconds = time.monotonic() - created
            # The episodes get what is left of the server's life, less what their container spends around them.
            episodes_timeout = server_minutes * 60 - startup_seconds - CONTAINER_OVERHEAD_S
            if episodes_timeout <= 0:
                raise RuntimeError(
                    f"the vLLM server took {startup_seconds:.0f} s to start, which leaves the episodes no time of "
                    f"--server_minutes {server_minutes}: raise --server_minutes"
                )
            command = build_command(url)
            rows_file = _build_rows_file(rows)
            started = time.monotonic()
            result = run_episodes.remote(snapshot, command, rows_file, api_key, episodes_timeout)
            episodes_seconds = time.monotonic() - started
        finally:
            # Already gone, or stopped by Modal at its timeout: an error from the Sandbox here must not lose the
            # results, and leaves the server's exit code unknown.
            server_exit_code = None
            with contextlib.suppress(Exception):
                server_exit_code = server.poll()
            with contextlib.suppress(Exception):
                server.terminate()
    played = {
        "serve_command": serve_command,
        "gpu": gpu,
        "server_minutes": server_minutes,
        "server_startup_seconds": round(startup_seconds, 1),
        "episodes_command": command,
        "episodes_seconds": round(episodes_seconds, 1),
        "server_exit_code": server_exit_code,
        "spark_job_ids": [row["spark_job_id"] for row in rows],
    }
    return result, played


def _play_scripted(
    snapshot: bytes,
    command: list[str],
    rows: list[Mapping[str, Any]] | None,
    scripted_minutes: int,
    selected: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Plays the scripted policy's episodes ``command`` for at most ``scripted_minutes`` minutes, on ``rows`` as the
    run's rows file when given. Returns what ``run_episodes`` returns and the field this policy adds to the run record
    once they end: the rows played, ``rows`` when ``selected`` says the launcher chose them, else the report's."""
    rows_file = None if rows is None else _build_rows_file(rows)
    result = run_episodes.remote(snapshot, command, rows_file, None, scripted_minutes * 60)
    if selected:
        return result, {"spark_job_ids": [row["spark_job_id"] for row in rows or ()]}
    report = result["report"]
    return result, {"spark_job_ids": None if report is None else [episode["id"] for episode in report["episodes"]]}


def _list_checkpoint_files(volume: str, model: str) -> list[str]:
    """The names of the files in the checkpoint directory ``model``, by its path from the root of the Modal Volume
    ``volume``. Raises ValueError when ``resolve_volume_path`` refuses the path, Modal refuses the Volume's name or the
    path, no Volume has that name, or the directory is missing from it or is a file."""
    path = resolve_volume_path(model)
    try:
        entries = modal.Volume.from_name(volume).listdir(f"/{path}")
    except (modal.exception.InvalidError, modal.exception.NotFoundError) as error:
        # Modal ends some of its messages with a period of their own.
        detail = str(error).rstrip().rstrip(".")
        raise ValueError(
            f"--model {model} in the Modal Volume {volume}: {detail}. Pass --model_volume a Volume that exists "
            f"and --model the path of a checkpoint directory in it"
        ) from None
    paths = [PurePosixPath("/", entry.path) for entry in entries]
    # A file lists as itself alone.
    if paths == [PurePosixPath("/", path)]:
        raise ValueError(
            f"--model {model} is a file of the Modal Volume {volume}, not a directory: pass the path of the "
            f"checkpoint directory"
        )
    return [listed.name for listed in paths]


def _read_dataset(path: Path) -> tuple[bytes, str]:
    """The bytes of the eval rows file ``path`` and their text. Raises ValueError naming --dataset when the file cannot
    be read or is no UTF-8."""
    try:
        content = path.read_bytes()
        return content, content.decode("utf-8")
    except OSError as error:
        raise ValueError(f"--dataset {path}: {error.strerror}: pass a JSONL file of eval rows") from None
    except UnicodeDecodeError as error:
        raise ValueError(
            f"--dataset {path}: {error.reason} at byte {error.start}: pass a UTF-8 JSONL file of eval rows"
        ) from None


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
    parser.add_argument(
        "--replay_seed",
        type=int,
        help="Under --backend replay, the client's replay_seed, which picks the recorded run a rerun returns, passed "
        "in the episodes' env_kwargs; runs that are compared pass the same one, or none (default: none, the client's "
        "own).",
    )
    parser.add_argument("--commit", default="HEAD", help="Commit whose code runs the episodes (default: %(default)s).")
    parser.add_argument(
        "--rows_per_job",
        type=int,
        help=f"Eval rows played per job and task, the first with no injected fault (default: {DEFAULT_ROWS_PER_JOB} "
        f"under --policy served; under --policy scripted, the rows --start and --num_examples select, which this "
        f"flag replaces).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help=f"A JSONL file of eval rows on this host to play in place of the commit's, such as the eval rows a "
        f"held-out split wrote; the run ships the rows it plays and records the file's path, row count and SHA-256 "
        f"(default: {EVAL_ROWS} of the commit).",
    )
    served = parser.add_argument_group("--policy served")
    scripted = parser.add_argument_group("--policy scripted")
    flags = {
        "served": [
            served.add_argument(
                "--model",
                help="A Nemotron 3.5 model, since the server runs Nemotron 3.5's tool-call and reasoning parsers: its "
                "Hub id, which is also its served name, or under --model_volume its checkpoint directory there.",
            ),
            served.add_argument(
                "--model_volume",
                help="A Modal Volume that holds the model, mounted read-only on the server. --model is then the "
                "checkpoint directory's path from the Volume's root, such as checkpoints/<run>/checkpoint-<step>, "
                "and the model is served under the Volume's name followed by that path (default: none, --model is a "
                "Hub id).",
            ),
            served.add_argument(
                "--chat_template",
                help="A chat template the commit holds, by its path from the repository root, for a model that "
                "ships none.",
            ),
            served.add_argument(
                "--hf_secret",
                help="A Modal Secret holding HF_TOKEN, for a gated or private model (default: none, which a public "
                "model needs).",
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
                help=f"Minutes the GPU server lives, start-up and episodes together, before Modal stops it, from "
                f"{MIN_SERVER_MINUTES} to {MAX_SERVER_MINUTES}; the episodes get what start-up leaves (default: "
                f"{DEFAULT_SERVER_MINUTES}).",
            ),
            served.add_argument(
                "--serve_args",
                help="More vllm serve flags as one string, after the launcher's own, so one given here overrides "
                "the launcher's; a flag the run is wired by is refused. One word starting with - is written "
                "--serve_args=<word>.",
            ),
            served.add_argument(
                "--episodes_args",
                help="More eval_env.py flags as one string, after the launcher's own, so one given here overrides "
                "the launcher's; a flag the run is wired by is refused. One word starting with - is written "
                "--episodes_args=<word>.",
            ),
        ],
        "scripted": [
            scripted.add_argument(
                "--scripted_policy",
                choices=get_args(ScriptedPolicy),
                help="The scripted command's --policy: rerun reruns the job unchanged, rules repairs its config by "
                "fixed rules (default: the scripted command's own).",
            ),
            scripted.add_argument(
                "--start",
                choices=get_args(ScriptedStart),
                help="The scripted command's --start: fault admits the eval rows that start from an injected fault, "
                "and any admits every eval row (default: the scripted command's own).",
            ),
            scripted.add_argument(
                "--num_examples",
                type=int,
                help="Eval rows played, the first that --start admits; 0 plays every one (default: the scripted "
                "command's own).",
            ),
            scripted.add_argument(
                "--scripted_minutes",
                type=int,
                help=f"Minutes the scripted episodes may run before they are stopped, at most {MAX_SCRIPTED_MINUTES} "
                f"(default: {DEFAULT_SCRIPTED_MINUTES}).",
            ),
        ],
    }
    return parser, flags


@app.local_entrypoint()
def main(*arguments: str) -> None:
    parser, flags = _build_parser()
    options = parser.parse_args(arguments)
    served = options.policy == "served"
    rows = dataset = template = model_path = served_name = None
    serve_args: list[str] = []
    episodes_args: list[str] = []
    try:
        if foreign := [
            action.option_strings[0]
            for policy, actions in flags.items()
            if policy != options.policy
            for action in actions
            if getattr(options, action.dest) is not None
        ]:
            raise ValueError(f"{', '.join(foreign)}: not a flag of --policy {options.policy}")
        if served and options.model is None:
            raise ValueError(
                "--policy served needs --model, the Hub id of the model to serve or its checkpoint directory in "
                "--model_volume"
            )
        if options.model_volume == HF_CACHE_VOLUME:
            raise ValueError(
                f"--model_volume {HF_CACHE_VOLUME} is the Volume the server keeps its Hub downloads in, mounted "
                f"writable at {HF_CACHE_MOUNT}: keep checkpoints in a Volume of their own"
            )
        if not served and options.rows_per_job is not None and (options.start, options.num_examples) != (None, None):
            raise ValueError(
                "--rows_per_job selects the rows a scripted run plays, as it does a served run's, in place of --start "
                "and --num_examples: pass it or them"
            )
        if served and options.max_model_len is not None and options.max_model_len <= TURN_MAX_TOKENS:
            raise ValueError(
                f"--max_model_len {options.max_model_len}: a turn may generate {TURN_MAX_TOKENS} tokens, so the "
                f"served context must hold more"
            )
        if (
            served
            and options.server_minutes is not None
            and not MIN_SERVER_MINUTES <= options.server_minutes <= MAX_SERVER_MINUTES
        ):
            raise ValueError(
                f"--server_minutes {options.server_minutes}: the server lives from {MIN_SERVER_MINUTES} to "
                f"{MAX_SERVER_MINUTES} minutes; a shorter life leaves the episodes none of it past the "
                f"{CONTAINER_OVERHEAD_S} s their container spends around them"
            )
        if not served and options.num_examples is not None and options.num_examples < 0:
            raise ValueError(
                f"--num_examples {options.num_examples}: pass how many eval rows to play, or 0 to play every one"
            )
        if (
            not served
            and options.scripted_minutes is not None
            and not 1 <= options.scripted_minutes <= MAX_SCRIPTED_MINUTES
        ):
            raise ValueError(
                f"--scripted_minutes {options.scripted_minutes}: the scripted episodes run from 1 to "
                f"{MAX_SCRIPTED_MINUTES} minutes"
            )
        if options.replay_seed is not None and options.backend != "replay":
            raise ValueError(
                f"--replay_seed {options.replay_seed}: only --backend replay returns recorded runs, which the seed "
                f"picks among; --backend {options.backend} runs Spark on every rerun: pass --backend replay, or drop "
                f"--replay_seed"
            )
        commit = resolve_commit(options.commit)
        reject_missing_scripts(commit, [EPISODES_SCRIPT if served else SCRIPTED_SCRIPT, ACCEPTANCE_SCRIPT])
        reject_changed_files(commit, PurePosixPath(*PACKAGE.split(".")))
        reject_output_dir(
            options.output_dir, [options.output_dir / name for name in (TRAJECTORIES_FILE, REPORT_FILE, RUN_FILE)]
        )
        if options.dataset is not None:
            content, text = _read_dataset(options.dataset)
            eval_rows = parse_rows(text, f"--dataset {options.dataset}")
            dataset = {
                "path": options.dataset.resolve().as_posix(),
                "rows": len(eval_rows),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        elif served or options.rows_per_job is not None:
            committed = read_committed_file(commit, EVAL_ROWS.as_posix()).decode("utf-8")
            eval_rows = parse_rows(committed, f"{EVAL_ROWS} of commit {commit}")
        if served or options.rows_per_job is not None:
            per_job = DEFAULT_ROWS_PER_JOB if options.rows_per_job is None else options.rows_per_job
            rows = select_rows(eval_rows, per_job)
        elif options.dataset is not None:
            rows = eval_rows
        if served:
            model_path, served_name = resolve_served_model(options.model, options.model_volume, MODEL_VOLUME_MOUNT)
            serve_args = shlex.split(options.serve_args or "")
            episodes_args = shlex.split(options.episodes_args or "")
            reject_rewiring_serve_flags(serve_args)
            reject_rewiring_episode_flags(episodes_args)
            if options.chat_template is not None:
                template = read_committed_file(commit, options.chat_template)
            if options.model_volume is not None:
                checkpoint_files = _list_checkpoint_files(options.model_volume, options.model)
                reject_unservable_checkpoint(options.model, options.model_volume, checkpoint_files)
        snapshot = build_snapshot(commit)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    env_kwargs = {"backend": options.backend}
    if options.replay_seed is not None:
        env_kwargs["replay_seed"] = options.replay_seed
    if served:
        build_command = functools.partial(
            build_episodes_command,
            RUN_DIR / ROWS_FILE,
            served_name,
            trajectories=RUN_DIR / TRAJECTORIES_FILE,
            env_kwargs=env_kwargs,
            extra_args=episodes_args,
        )
        # Parsed before the output directory is claimed, at a URL that only has to parse.
        if refusal := find_episodes_refusal.remote(snapshot, build_command("https://server.invalid")):
            parser.error(f"{EPISODES_SCRIPT} of commit {commit} refuses the episodes command:\n{refusal}")
        play = functools.partial(
            _play_served, options, model_path, served_name, snapshot, rows, template, serve_args, build_command
        )
        # Its episodes command holds the server's URL, known only once the server answers.
        claimed = {}
    else:
        selected = options.rows_per_job is not None
        if selected:
            # Every row the launcher selected, whatever it starts from.
            selection = {"start": "any", "num_examples": 0, "dataset": RUN_DIR / ROWS_FILE}
        else:
            selection = {"start": options.start, "num_examples": options.num_examples}
            if rows is not None:
                selection["dataset"] = RUN_DIR / ROWS_FILE
        command = build_scripted_command(
            RUN_DIR / TRAJECTORIES_FILE, env_kwargs=env_kwargs, policy=options.scripted_policy, **selection
        )
        scripted_minutes = DEFAULT_SCRIPTED_MINUTES if options.scripted_minutes is None else options.scripted_minutes
        play = functools.partial(_play_scripted, snapshot, command, rows, scripted_minutes, selected)
        claimed = {"scripted_minutes": scripted_minutes, "episodes_command": command}
    record = {
        "commit": commit,
        "policy": options.policy,
        "model": options.model,
        "model_volume": options.model_volume,
        "chat_template": options.chat_template,
        "hf_secret": options.hf_secret,
        "backend": options.backend,
        "replay_seed": options.replay_seed,
        "dataset": dataset,
        "episodes_image": {"base": HALO_IMAGE, "apt": [JAVA_PACKAGE], "pip": [f"pyspark=={PYSPARK_VERSION}"]},
        "server_image": VLLM_IMAGE if served else None,
        **claimed,
        "finished": False,
    }
    options.output_dir.mkdir(parents=True, exist_ok=True)
    run_path = options.output_dir / RUN_FILE
    # Claimed exclusively before the server starts or an episode runs, so a second run into this directory is refused
    # before it costs GPU time or writes a result.
    with run_path.open("x", encoding="utf-8") as file:
        file.write(f"{json.dumps(record, indent=2)}\n")
    print(f"commit {commit}: {options.policy} episodes, run record in {run_path}", flush=True)
    result, played = play()
    report = result["report"]
    if report is not None:
        print(json.dumps(report, indent=2), flush=True)
    # Created exclusively, so a result another run wrote there since the check above is never overwritten.
    outputs = [(TRAJECTORIES_FILE, result["trajectories"])]
    outputs += [] if report is None else [(REPORT_FILE, f"{json.dumps(report, indent=2)}\n")]
    for name, text in outputs:
        with (options.output_dir / name).open("xb") as file:
            file.write(text.encode("utf-8"))
    record |= {
        "java_version": result["java_version"],
        "pyspark_version": result["pyspark_version"],
        **played,
        "acceptance_error": result["acceptance_error"],
        "finished": True,
    }
    run_path.write_text(f"{json.dumps(record, indent=2)}\n", encoding="utf-8")
    print(f"results and run record in {options.output_dir}", flush=True)
    failures = []
    if played.get("server_exit_code") is not None:
        failures.append(
            f"the vLLM server exited with {played['server_exit_code']} before the episodes ended, so no request after "
            f"that was answered; its output above shows why, and one Modal stopped at --server_minutes needs more"
        )
    if report is None:
        failures.append(f"the acceptance check wrote no report: {result['acceptance_error']}")
    if failures:
        raise SystemExit("\n".join(failures))
    if result["verdict"] != 0:
        raise SystemExit(result["verdict"])
