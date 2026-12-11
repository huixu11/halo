"""SparkPilot post-training on Modal, one stage per call, from one commit's files: collect offline rows from a served
policy, evaluate one, copy the SFT recipe's Base with trained rows of its chat tokens, train the SFT or offline GRPO
recipe on a collection, or record real Spark runs for the replay table. Every file lands under /<run>/ on the Modal
Volume sparkpilot-runs. Usage, from the repository root, with each stage's flags on the SparkPilot page:

    modal run -m scripts.environments.sparkpilot.modal_training <stage> --run <run> ..."""

from __future__ import annotations

import argparse
import collections
import contextlib
import http.client
import itertools
import json
import os
import secrets
import shlex
import subprocess
import threading
import time
import urllib.request
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

import modal

from scripts.environments.sparkpilot.episode_run import JAVA_PACKAGE, PYSPARK_VERSION, build_serve_command
from scripts.environments.sparkpilot.repository import (
    WORKSPACE,
    build_snapshot,
    build_workspace_env,
    read_committed_file,
    reject_changed_files,
    resolve_commit,
    unpack_snapshot,
)
from scripts.environments.sparkpilot.training_run import (
    RECIPES,
    RECORD_FILE,
    RECORD_SNAPSHOT,
    RUNS_MOUNT,
    STAGE_DATA,
    build_collect_command,
    build_evaluate_command,
    build_open_swe_command,
    build_plans_command,
    build_record_run_command,
    build_record_specs_command,
    build_rows_command,
    build_spark_check_command,
    build_train_command,
    fill_recipe_dataset,
    require_recipe_model,
    run_dir,
)

CPU_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# The training image by the architecture of the GPU it runs on.
TRAIN_IMAGES = {
    "hopper": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "blackwell": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
}
# The training GPUs by their architecture.
TRAIN_GPU_ARCH = {"H100": "hopper", "H200": "hopper", "B200": "blackwell"}
PACKAGE = "scripts.environments.sparkpilot"
RUNS_VOLUME = "sparkpilot-runs"
HF_CACHE_VOLUME = "sparkpilot-hf-cache"
HF_CACHE_MOUNT = PurePosixPath("/hf-cache")
HF_SECRET = "huggingface-secret"
CHAT_TEMPLATE = "jinja-templates/nemotron/nemotron-3.5-lightning.jinja"
CHAT_TEMPLATE_PATH = PurePosixPath("/sparkpilot/chat_template.jinja")
PORT = 8000
DEFAULT_SERVE_GPU = "H200"
DEFAULT_MAX_MODEL_LEN = 32768
# Sequences the server runs at once: the collector's default 8 rows in flight, each branching 8 candidates.
DEFAULT_MAX_NUM_SEQS = 64
DEFAULT_SERVER_MINUTES = 240
# Modal's longest Sandbox and Function life.
MAX_MINUTES = 24 * 60
SERVER_STARTUP_TIMEOUT_S = 30 * 60
# Unpacking the commit and returning, beyond the client command's own limit.
CLIENT_OVERHEAD_S = 120
# How often a long client run publishes what it wrote to the runs volume.
COMMIT_INTERVAL_S = 300
TRAIN_GPUS = 8
OPEN_SWE_TIMEOUT_S = 2 * 3600
COPY_ROWS_TIMEOUT_S = 2 * 3600
SPARK_CHECK_TIMEOUT_S = 3600
TRAIN_TIMEOUT_S = MAX_MINUTES * 60
LOG_TAIL_LINES = 80
# Spark runs recorded at once, one per container: more crowd Modal's hosts and widen the spread of one cell's repeats.
RECORD_CONTAINERS = 10
# The runner's own 300 s limit on a run, plus the JVMs' start and stop.
RECORD_RUN_TIMEOUT_S = 600
RECORD_HOST = "modal"

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

_TRAIN_ENV = {
    "HF_HOME": HF_CACHE_MOUNT.as_posix(),
    "HF_DATASETS_CACHE": "/tmp/hf-datasets",
    "TMPDIR": "/tmp",
    "HALO_DATA_ROOT": "/tmp",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}
# The client stages run real Spark on the releases the replay table was recorded on: the check, and a live backend.
client_image = (
    modal.Image.from_registry(CPU_IMAGE)
    .entrypoint([])
    .apt_install(JAVA_PACKAGE)
    .uv_pip_install(f"pyspark=={PYSPARK_VERSION}")
    .add_local_python_source(PACKAGE)
)
train_images = {
    arch: modal.Image.from_registry(image).entrypoint([]).add_local_python_source(PACKAGE)
    for arch, image in TRAIN_IMAGES.items()
}
vllm_image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
runs = modal.Volume.from_name(RUNS_VOLUME, create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name(HF_CACHE_VOLUME, create_if_missing=True, version=2)
app = modal.App("sparkpilot-training", include_source=False)
# The record runs whose snapshot this container has unpacked over the workspace.
unpacked_record_runs: set[str] = set()


def _commit_every(interval_s: float, stop: threading.Event) -> None:
    while not stop.wait(interval_s):
        runs.commit()


@app.function(
    image=client_image,
    cpu=4.0,
    memory=16 * 1024,
    volumes={RUNS_MOUNT.as_posix(): runs},
    timeout=MAX_MINUTES * 60,
)
def run_client(snapshot: bytes, run: str, command: list[str], api_key: str, timeout_s: float) -> int:
    """Runs the client ``command`` (collection, evaluation, conversion or the Spark check) for at most ``timeout_s`` seconds from the
    commit in the gzipped tar ``snapshot``, with ``api_key`` as the server's key and ``/<run>/`` created first,
    publishing its files on the runs volume every COMMIT_INTERVAL_S seconds and at the end. Returns its exit code, -1
    when it ran out of time."""
    unpack_snapshot(snapshot, WORKSPACE)
    runs.reload()
    Path(run_dir(run)).mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    committer = threading.Thread(target=_commit_every, args=(COMMIT_INTERVAL_S, stop), daemon=True)
    committer.start()
    try:
        env = build_workspace_env(WORKSPACE) | {"OPENAI_API_KEY": api_key}
        return subprocess.run(command, cwd=WORKSPACE, env=env, timeout=timeout_s).returncode
    except subprocess.TimeoutExpired:
        print(f"{shlex.join(command)} ran past its {timeout_s:.0f} s; rerun the same command to resume", flush=True)
        return -1
    finally:
        stop.set()
        committer.join()
        runs.commit()


@app.function(
    image=client_image,
    cpu=4.0,
    # The one rewritten shard the copy holds at a time, twice over while that shard is written.
    memory=32 * 1024,
    volumes={RUNS_MOUNT.as_posix(): runs, HF_CACHE_MOUNT.as_posix(): hf_cache},
    secrets=[modal.Secret.from_name(HF_SECRET)],
    timeout=COPY_ROWS_TIMEOUT_S,
)
def copy_rows(snapshot: bytes, run: str, command: list[str]) -> int:
    """Runs ``command``, the copy of a base checkpoint with a donor's rows of named tokens, from the commit in the
    gzipped tar ``snapshot``, with ``/<run>/`` created first and the Hub cache on its volume, then publishes the run's
    files on the runs volume. Returns its exit code."""
    unpack_snapshot(snapshot, WORKSPACE)
    runs.reload()
    Path(run_dir(run)).mkdir(parents=True, exist_ok=True)
    print(shlex.join(command), flush=True)
    try:
        env = build_workspace_env(WORKSPACE) | {"HF_HOME": HF_CACHE_MOUNT.as_posix()}
        return subprocess.run(command, cwd=WORKSPACE, env=env).returncode
    finally:
        runs.commit()


@app.function(
    image=client_image,
    cpu=4.0,
    memory=16 * 1024,
    volumes={RUNS_MOUNT.as_posix(): runs},
    timeout=RECORD_RUN_TIMEOUT_S,
    max_containers=RECORD_CONTAINERS,
)
def record_one(run: str, spec: dict) -> dict:
    """Runs the job of one runner ``specs`` line on real Spark from the commit ``record_grid`` saved under ``/<run>/``
    and returns its record, with the cell's index. Raises CalledProcessError when the runner fails."""
    if run not in unpacked_record_runs:
        runs.reload()
        unpack_snapshot((Path(run_dir(run)) / RECORD_SNAPSHOT).read_bytes(), WORKSPACE)
        unpacked_record_runs.add(run)
    done = subprocess.run(
        build_record_run_command(spec, RECORD_HOST),
        cwd=WORKSPACE,
        env=build_workspace_env(WORKSPACE),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout.splitlines()[-1]) | {"cell_index": spec["cell_index"]}


def _recorded_ids(path: Path) -> set[str]:
    """The record ids ``path`` holds, after cutting off a last line a crash tore."""
    if not path.exists():
        return set()
    text = path.read_text()
    whole = text[: text.rfind("\n") + 1]
    if whole != text:
        path.write_text(whole)
    return {json.loads(line)["record_id"] for line in whole.splitlines()}


@app.function(image=client_image, volumes={RUNS_MOUNT.as_posix(): runs}, timeout=MAX_MINUTES * 60)
def record_grid(snapshot: bytes, run: str, jobs: list[str], repeats: int) -> int:
    """Records ``repeats`` runs of every code variant and grid cell of ``jobs`` on real Spark into ``replay.jsonl``
    under ``/<run>/``, skipping the record ids already there, then every job's plans and key-skew stats. Returns the
    number of runs the runner failed to record; rerunning the stage records just those."""
    unpack_snapshot(snapshot, WORKSPACE)
    runs.reload()
    out = Path(run_dir(run))
    out.mkdir(parents=True, exist_ok=True)
    (out / RECORD_SNAPSHOT).write_bytes(snapshot)
    runs.commit()
    env = build_workspace_env(WORKSPACE)
    listed = subprocess.run(
        build_record_specs_command(jobs, repeats), cwd=WORKSPACE, env=env, capture_output=True, text=True, check=True
    )
    specs = [json.loads(line) for line in listed.stdout.splitlines()]
    done = _recorded_ids(out / RECORD_FILE)
    todo = [spec for spec in specs if spec["record_id"] not in done]
    print(f"{len(specs)} runs of {', '.join(jobs)}: {len(todo)} to record", flush=True)
    stop = threading.Event()
    committer = threading.Thread(target=_commit_every, args=(COMMIT_INTERVAL_S, stop), daemon=True)
    committer.start()
    unrecorded = 0
    try:
        with (out / RECORD_FILE).open("a") as f:
            results = record_one.map(itertools.repeat(run), todo, order_outputs=False, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    unrecorded += 1
                    print(f"a run was not recorded: {result!r}", flush=True)
                    continue
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
        subprocess.run(build_plans_command(run_dir(run)), cwd=WORKSPACE, env=env, check=True)
    finally:
        stop.set()
        committer.join()
        runs.commit()
    return unrecorded


def _train(snapshot: bytes, stage: str, data: str, run: str, model: str, extra_args: list[str]) -> int:
    """Trains ``stage``'s recipe on the collection run ``data`` into ``/<run>/`` from the commit in ``snapshot``."""
    unpack_snapshot(snapshot, WORKSPACE)
    runs.reload()
    recipe = fill_recipe_dataset((WORKSPACE / RECIPES[stage]).read_text(), run_dir(data) / STAGE_DATA[stage])
    recipe_path = run_dir(run) / "recipe.yaml"
    Path(recipe_path).parent.mkdir(parents=True, exist_ok=True)
    Path(recipe_path).write_text(recipe)
    command = build_train_command(
        stage, recipe_path, run_dir(run) / "output", model=model, nproc=TRAIN_GPUS, extra_args=extra_args
    )
    print(shlex.join(command), flush=True)
    try:
        return subprocess.run(command, cwd=WORKSPACE, env=build_workspace_env(WORKSPACE) | _TRAIN_ENV).returncode
    finally:
        runs.commit()


_TRAIN_FUNCTION = {
    "volumes": {RUNS_MOUNT.as_posix(): runs, HF_CACHE_MOUNT.as_posix(): hf_cache},
    "secrets": [modal.Secret.from_name(HF_SECRET)],
    "timeout": TRAIN_TIMEOUT_S,
}


# Declared without a GPU, which each call names (with_options), so a run claims only the GPU it uses.
@app.function(image=train_images["hopper"], **_TRAIN_FUNCTION)
def train_hopper(snapshot: bytes, stage: str, data: str, run: str, model: str, extra_args: list[str]) -> int:
    """``_train`` on Hopper GPUs."""
    return _train(snapshot, stage, data, run, model, extra_args)


@app.function(image=train_images["blackwell"], **_TRAIN_FUNCTION)
def train_blackwell(snapshot: bytes, stage: str, data: str, run: str, model: str, extra_args: list[str]) -> int:
    """``_train`` on Blackwell GPUs."""
    return _train(snapshot, stage, data, run, model, extra_args)


TRAIN_FUNCTIONS = {"hopper": train_hopper, "blackwell": train_blackwell}


def _keep_tail(stream: Iterable[str], tail: collections.deque[str], api_key: str) -> None:
    for line in stream:
        tail.append(line.rstrip("\n").replace(api_key, "<api key>"))


def _wait_until_healthy(server: modal.Sandbox, created: float, tail: collections.deque[str]) -> str:
    """The server's URL once it answers on /health; raises with the tail of its output when it exits first or is not
    healthy SERVER_STARTUP_TIMEOUT_S after ``created``."""
    deadline = created + SERVER_STARTUP_TIMEOUT_S
    url = server.tunnels(timeout=int(deadline - time.monotonic()))[PORT].url
    while server.poll() is None and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=10):
                return url
        except (OSError, http.client.HTTPException):
            time.sleep(5)
    state = "was not healthy in time" if server.poll() is None else f"exited with {server.returncode}"
    raise RuntimeError(f"the vLLM server {state}:\n" + "\n".join(tail))


def _serve_and_run(options: argparse.Namespace, snapshot: bytes, template: bytes | None) -> int:
    """Serves ``options.model`` on a GPU Sandbox and runs the stage's client against it; the Sandbox is terminated
    however the run ends. Returns the client's exit code."""
    api_key = secrets.token_urlsafe(32)
    image, chat_template = vllm_image, None
    if template is not None:
        local = Path(f"/tmp/sparkpilot-{secrets.token_hex(4)}.jinja")
        local.write_bytes(template)
        image = vllm_image.add_local_file(local, CHAT_TEMPLATE_PATH.as_posix(), copy=True)
        chat_template = CHAT_TEMPLATE_PATH.as_posix()
    extra = ["--max-num-seqs", str(options.max_num_seqs), *shlex.split(options.serve_args or "")]
    serve_command = build_serve_command(
        options.model,
        options.model,
        PORT,
        max_model_len=options.max_model_len,
        chat_template=chat_template,
        extra_args=extra,
    )
    print(f"serving {options.model} on one {options.gpu} for at most {options.server_minutes} minutes", flush=True)
    created = time.monotonic()
    server = modal.Sandbox.create(
        *serve_command,
        app=app,
        image=image,
        gpu=options.gpu,
        volumes={HF_CACHE_MOUNT.as_posix(): hf_cache, RUNS_MOUNT.as_posix(): runs},
        env={"HF_HOME": HF_CACHE_MOUNT.as_posix(), "VLLM_API_KEY": api_key, "VLLM_SERVER_DEV_MODE": "0"},
        secrets=[modal.Secret.from_name(HF_SECRET)],
        encrypted_ports=[PORT],
        timeout=options.server_minutes * 60,
    )
    try:
        tail: collections.deque[str] = collections.deque(maxlen=LOG_TAIL_LINES)
        for stream in (server.stdout, server.stderr):
            threading.Thread(target=_keep_tail, args=(stream, tail, api_key), daemon=True).start()
        url = _wait_until_healthy(server, created, tail)
        client_timeout = options.server_minutes * 60 - (time.monotonic() - created) - CLIENT_OVERHEAD_S
        if client_timeout <= 0:
            raise RuntimeError("the server's start-up used all of --server_minutes: raise it")
        run = run_dir(options.run)
        client_args = shlex.split(options.client_args or "")
        if options.stage == "collect":
            command = build_collect_command(options.model, url, run, sft=options.sft, extra_args=client_args)
        else:
            command = build_evaluate_command(options.model, url, run, client_args)
        print(shlex.join(command), flush=True)
        return run_client.remote(snapshot, options.run, command, api_key, client_timeout)
    finally:
        with contextlib.suppress(Exception):
            server.terminate()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "stage", choices=("collect", "evaluate", "open-swe", "spark-check", "record", "rows", "sft", "grpo")
    )
    parser.add_argument("--run", required=True, help=f"The run's directory on the {RUNS_VOLUME} volume.")
    parser.add_argument("--commit", default="HEAD", help="Commit whose code runs the stage (default: %(default)s).")
    served = parser.add_argument_group("collect and evaluate")
    served.add_argument("--model", help="Hub id, or a checkpoint path under /runs, to serve.")
    served.add_argument(
        "--chat_template", help=f"A template in the commit for a model that ships none ({CHAT_TEMPLATE})."
    )
    served.add_argument("--sft", action="store_true", help="collect: also write SFT rows (sft.jsonl).")
    served.add_argument("--gpu", default=DEFAULT_SERVE_GPU, help="The server's GPU (default: %(default)s).")
    served.add_argument("--max_model_len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    served.add_argument("--max_num_seqs", type=int, default=DEFAULT_MAX_NUM_SEQS)
    served.add_argument("--server_minutes", type=int, default=DEFAULT_SERVER_MINUTES, help=f"At most {MAX_MINUTES}.")
    served.add_argument("--serve_args", help="More vllm serve flags as one string.")
    served.add_argument(
        "--client_args",
        help="More offline.py, evaluate.py, (open-swe) open_swe_traces.py or (spark-check) spark_check.py flags as "
        "one string, e.g. '--limit 50'.",
    )
    recorded = parser.add_argument_group("record (launch with modal run --detach: it runs for hours)")
    recorded.add_argument("--jobs", nargs="+", help="The jobs whose every variant and grid cell to record.")
    recorded.add_argument("--repeats", type=int, default=3, help="Runs per cell (default: %(default)s).")
    trained = parser.add_argument_group("sft and grpo")
    trained.add_argument("--data", help="The collection run whose sft.jsonl (sft) or rows.jsonl (grpo) trains.")
    trained.add_argument(
        "--init",
        help="The checkpoint to start from, required: for sft /runs/<rows run>/model, the Base with the chat tokens' "
        "trained rows the rows stage copies in, or another checkpoint; for grpo /runs/<sft run>/output/checkpoint-N.",
    )
    trained.add_argument(
        "--train_args",
        help="Scalar overrides of the recipe as one string, written --train_args='--max_length=16384 ...'.",
    )
    trained.add_argument("--train_gpu", choices=sorted(TRAIN_GPU_ARCH), default="H200")
    return parser


@app.local_entrypoint()
def main(*arguments: str) -> None:
    parser = _build_parser()
    options = parser.parse_args(arguments)
    served = options.stage in ("collect", "evaluate")
    template = base = None
    try:
        run_dir(options.run)
        if served and options.model is None:
            raise ValueError(f"{options.stage} needs --model")
        if served and not 1 <= options.server_minutes <= MAX_MINUTES:
            raise ValueError(f"--server_minutes runs from 1 to {MAX_MINUTES}")
        if options.stage in ("sft", "grpo") and options.data is None:
            raise ValueError(f"{options.stage} needs --data, the collection run it trains on")
        if options.stage == "grpo" and options.init is None:
            raise ValueError("grpo needs --init, the SFT checkpoint it starts from")
        if options.stage == "sft" and options.init is None:
            raise ValueError(
                "sft needs --init: the recipe's Base release never trained its chat tokens' rows, so start from "
                "/runs/<rows run>/model, the copy the rows stage writes, or another checkpoint"
            )
        if options.stage == "record" and not options.jobs:
            raise ValueError("record needs --jobs")
        if options.stage != "collect" and options.sft:
            raise ValueError("--sft is a collect flag")
        commit = resolve_commit(options.commit)
        reject_changed_files(commit, PurePosixPath(*PACKAGE.split(".")))
        if options.chat_template is not None:
            template = read_committed_file(commit, options.chat_template)
        if options.stage == "rows":
            base = require_recipe_model(read_committed_file(commit, RECIPES["sft"]).decode())
        snapshot = build_snapshot(commit)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"commit {commit}: {options.stage} into {RUNS_VOLUME}:/{options.run}/", flush=True)
    if served:
        code = _serve_and_run(options, snapshot, template)
    elif options.stage == "open-swe":
        command = build_open_swe_command(run_dir(options.run), shlex.split(options.client_args or ""))
        code = run_client.remote(snapshot, options.run, command, "", OPEN_SWE_TIMEOUT_S)
    elif options.stage == "spark-check":
        command = build_spark_check_command(run_dir(options.run), shlex.split(options.client_args or ""))
        code = run_client.remote(snapshot, options.run, command, "", SPARK_CHECK_TIMEOUT_S)
    elif options.stage == "record":
        code = record_grid.remote(snapshot, options.run, options.jobs, options.repeats)
    elif options.stage == "rows":
        code = copy_rows.remote(snapshot, options.run, build_rows_command(base, run_dir(options.run)))
    else:
        train = TRAIN_FUNCTIONS[TRAIN_GPU_ARCH[options.train_gpu]].with_options(
            gpu=f"{options.train_gpu}:{TRAIN_GPUS}"
        )
        train_args = shlex.split(options.train_args or "")
        code = train.remote(snapshot, options.stage, options.data, options.run, options.init, train_args)
    if code != 0:
        raise SystemExit(code)
