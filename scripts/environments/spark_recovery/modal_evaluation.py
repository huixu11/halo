"""Evaluates a model on Modal: a GPU Sandbox serves it with vLLM from Halo's vLLM image behind a Modal tunnel, and each
seed's eval command runs against it in turn, in a CPU container of the Halo image, from a `git archive` of one commit.
Usage, from the repository root: ``modal run -m scripts.environments.spark_recovery.modal_evaluation --model <hub id>
--seeds 0,1,2 --table <dir> --split <file> --output_dir <dir> [--items <n>] [--draw <n>] [--commit <ref>]`` writes
each seed's report-seed<k>.json and records-seed<k>.jsonl to the output directory."""

from __future__ import annotations

import argparse
import collections
import gzip
import io
import json
import os
import secrets
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.request
from collections.abc import Iterable
from pathlib import Path

import modal

from scripts.environments.spark_recovery.evaluation import ITEMS_PER_DRAW, REPORTED_DRAW, heldout_draw
from scripts.environments.spark_recovery.replay_table import RUNS_FILE, TABLE_FILE, load_replay_table
from scripts.environments.spark_recovery.scenario_split import load_scenario_split
from scripts.environments.spark_recovery.served_eval import (
    REPO_ROOT,
    build_eval_command,
    build_serve_command,
    parse_seeds,
    reject_output_dir,
    seed_output_paths,
)

# The eval command needs no GPU, so either Halo image runs it on a CPU-only container.
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# 24 GB: the 8 GB of a 4B model's bf16 weights and the KV cache of every request the eval keeps in flight.
GPU = "L4"
PORT = 8000
HF_CACHE = "/hf-cache"
WORKSPACE = Path("/workspace")
SERVER_STARTUP_TIMEOUT_S = 20 * 60
EVAL_TIMEOUT_S = 30 * 60
# Beyond the eval command's own time limit: unpacking the commit and returning the records.
CONTAINER_OVERHEAD_S = 120
LOG_TAIL_LINES = 80

# Image Builder 2025.06 keeps Modal's runtime apart from each image's Python packages (human-docs/modal.md).
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

halo_image = (
    modal.Image.from_registry(HALO_IMAGE).entrypoint([]).add_local_python_source("scripts.environments.spark_recovery")
)
# A Sandbox runs the server as `docker run` would, with no Modal Python in the container: the image's PYTHONPATH puts
# its own sitecustomize ahead of the one a Modal function needs to import its dependencies.
vllm_image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
hf_cache = modal.Volume.from_name("spark-recovery-hf-cache", create_if_missing=True, version=2)
# A container imports only the package halo_image adds; the eval command itself runs from the commit's snapshot.
app = modal.App("spark-recovery-evaluation", include_source=False)


@app.function(image=halo_image, cpu=2.0, memory=4096, timeout=EVAL_TIMEOUT_S + CONTAINER_OVERHEAD_S)
def run_eval(
    snapshot: bytes,
    table_files: dict[str, bytes],
    split: bytes,
    model: str,
    seed: int,
    items: int | None,
    draw: int | None,
    base_url: str,
    api_key: str,
) -> tuple[dict, str]:
    """Runs seed ``seed``'s eval command against ``base_url`` with ``api_key``, from the commit in the gzipped tar
    ``snapshot`` unpacked over an emptied /workspace, on the replay table's files ``table_files`` and the split file
    ``split``. Returns the report it prints and its per-item records; raises with its output, the key masked, when it
    exits with an error."""
    for entry in WORKSPACE.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    with tarfile.open(fileobj=io.BytesIO(snapshot), mode="r:gz") as archive:
        archive.extractall(WORKSPACE, filter="tar")
    with tempfile.TemporaryDirectory() as scratch:
        inputs = Path(scratch)
        table_dir, split_path, records = inputs / "table", inputs / "split.json", inputs / "records.jsonl"
        table_dir.mkdir()
        for name, content in table_files.items():
            (table_dir / name).write_bytes(content)
        split_path.write_bytes(split)
        command = build_eval_command(model, seed, table_dir, split_path, base_url, records, items, draw)
        # The image's environment as `docker run -e PYTHONPATH=/workspace` gives it, without Modal's own variables.
        env = {name: value for name, value in os.environ.items() if not name.startswith("MODAL_")}
        env |= {"PYTHONPATH": str(WORKSPACE), "VLLM_API_KEY": api_key}
        completed = subprocess.run(
            command, cwd=WORKSPACE, env=env, capture_output=True, text=True, timeout=EVAL_TIMEOUT_S
        )
        if completed.returncode != 0:
            output = "\n".join((completed.stderr + completed.stdout).splitlines()[-LOG_TAIL_LINES:])
            raise RuntimeError(
                f"seed {seed}: {shlex.join(command)} exited with {completed.returncode}:\n"
                + output.replace(api_key, "<api key>")
            )
        return json.loads(completed.stdout.splitlines()[-1]), records.read_text(encoding="utf-8")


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


def _git(*arguments: str) -> bytes:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *arguments], check=True, capture_output=True).stdout


@app.local_entrypoint()
def main(*arguments: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="The model's Hub id, which is also its served name.")
    parser.add_argument("--seeds", required=True, help="Comma-separated seeds, one eval each, such as 0,1,2.")
    parser.add_argument("--table", type=Path, required=True, help="The replay table's directory.")
    parser.add_argument("--split", type=Path, required=True, help="The scenario split's JSON file.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="A directory outside the repository, holding no result of these seeds yet, to write each seed's report "
        "and records to.",
    )
    parser.add_argument("--items", type=int, help="Items per draw (default: the eval command's).")
    parser.add_argument("--draw", type=int, help="Draw of the held-out pool (default: the eval command's).")
    parser.add_argument("--commit", default="HEAD", help="Commit whose eval command runs (default: %(default)s).")
    options = parser.parse_args(arguments)
    try:
        seeds = parse_seeds(options.seeds)
        reject_output_dir(options.output_dir, seeds)
        replay_table = load_replay_table(options.table)
        # The draw the eval command takes, with its defaults for an omitted flag: refused here, before a GPU starts.
        heldout_draw(
            replay_table,
            load_scenario_split(options.split, replay_table),
            ITEMS_PER_DRAW if options.items is None else options.items,
            REPORTED_DRAW if options.draw is None else options.draw,
        )
        commit = _git("rev-parse", "--verify", "--quiet", f"{options.commit}^{{commit}}").decode().strip()
    except (ValueError, OSError) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError:
        parser.error(f"--commit {options.commit} names no commit of {REPO_ROOT}")
    snapshot = gzip.compress(_git("-c", "core.autocrlf=false", "archive", "--format=tar", commit))
    table_files = {name: (options.table / name).read_bytes() for name in (TABLE_FILE, RUNS_FILE)}
    split = options.split.read_bytes()
    # A fresh key per run, which only the server and the eval command ever hold.
    api_key = secrets.token_urlsafe(32)
    options.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"commit {commit}: {options.model} on one {GPU}, seeds {', '.join(map(str, seeds))}", flush=True)
    server = modal.Sandbox.create(
        *build_serve_command(options.model, PORT),
        app=app,
        image=vllm_image,
        gpu=GPU,
        volumes={HF_CACHE: hf_cache},
        # The image turns development mode on, whose routes take no key, and the tunnel is public.
        env={"HF_HOME": HF_CACHE, "VLLM_API_KEY": api_key, "VLLM_SERVER_DEV_MODE": "0"},
        encrypted_ports=[PORT],
        timeout=SERVER_STARTUP_TIMEOUT_S + len(seeds) * (EVAL_TIMEOUT_S + CONTAINER_OVERHEAD_S),
    )
    tail: collections.deque[str] = collections.deque(maxlen=LOG_TAIL_LINES)
    # `modal run` prints the server's output itself: a GPU Sandbox runs on Modal's V1 Sandbox backend, whose output
    # joins the app's log stream. These threads read it again only for the tail a failed start's error carries.
    readers = [
        threading.Thread(target=_keep_tail, args=(stream, tail, api_key), daemon=True)
        for stream in (server.stdout, server.stderr)
    ]
    for reader in readers:
        reader.start()
    try:
        url = server.tunnels(timeout=SERVER_STARTUP_TIMEOUT_S)[PORT].url
        _wait_until_healthy(server, url, readers, tail)
        for seed in seeds:
            print(f"seed {seed}: running the eval", flush=True)
            report, records = run_eval.remote(
                snapshot, table_files, split, options.model, seed, options.items, options.draw, f"{url}/v1", api_key
            )
            print(json.dumps(report), flush=True)
            # Written as each seed finishes, so a later seed's failure keeps the results already paid for.
            report_path, records_path = seed_output_paths(options.output_dir, seed)
            with report_path.open("xb") as file:
                file.write(f"{json.dumps(report)}\n".encode())
            with records_path.open("xb") as file:
                file.write(records.encode())
    finally:
        server.terminate()
    print(f"reports and records in {options.output_dir}", flush=True)
