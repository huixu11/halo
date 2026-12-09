"""Run a 12-scenario SparkPilot teacher replay on Modal.

Run with `modal run --profile PROFILE scripts/environments/inference/sparkpilot_replay_modal.py`.
The sparkpilot-sft Volume must contain inputs/sparkpilot-replay.tar.gz and inputs/lightning.jinja.
"""

import json
import subprocess
import sys
import tarfile
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

import modal

ROOT = Path("/mnt/sparkpilot")
WORKSPACE = Path("/workspace")
MODEL = "sparkpilot-teacher"
VLLM_URL = "http://127.0.0.1:8000/v1"
CHAT_PATH = "/v1/chat/completions"
SCENARIOS = 12
SERVICE_PACKAGE = "halo.environments.tasks.sparkpilot_service"
EVALUATOR = f"{SERVICE_PACKAGE}.evaluate"

app = modal.App("sparkpilot-teacher-replay")
volume = modal.Volume.from_name("sparkpilot-sft")
mounts = {str(ROOT): volume}
teacher_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .entrypoint([])
    .pip_install("modal==1.6.4")
    .env({"HF_HOME": str(ROOT / "hf")})
)
replay_image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])


@app.cls(image=teacher_image, gpu="H200:2", volumes=mounts, timeout=1800, max_containers=1)
class Teacher:
    @modal.enter()
    def start(self) -> None:
        self.server = subprocess.Popen(
            [
                "vllm",
                "serve",
                "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
                "--served-model-name",
                MODEL,
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--tensor-parallel-size",
                "2",
                "--trust-remote-code",
                "--mamba-ssm-cache-dtype",
                "float32",
                "--max-model-len",
                "16384",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "qwen3_coder",
                "--reasoning-parser",
                "nemotron_v3",
                "--chat-template",
                str(ROOT / "inputs/lightning.jinja"),
            ]
        )
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            if self.server.poll() is not None:
                raise RuntimeError(f"vLLM exited with code {self.server.returncode}")
            try:
                with urlopen(f"{VLLM_URL}/models", timeout=2) as response:
                    if any(entry["id"] == MODEL for entry in json.load(response)["data"]):
                        return
            except (URLError, TimeoutError):
                pass
            time.sleep(5)
        self.stop()
        raise TimeoutError("Lightning Instruct did not become ready")

    @modal.exit()
    def stop(self) -> None:
        if self.server.poll() is None:
            self.server.terminate()
            try:
                self.server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.server.kill()
                self.server.wait()

    @modal.method()
    def ready(self) -> str:
        return MODEL

    @modal.method()
    def complete(self, payload: bytes) -> tuple[int, bytes]:
        body = json.loads(payload)
        body["chat_template_kwargs"] = {"enable_thinking": False}
        request = Request(
            f"{VLLM_URL}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=180) as response:
                return response.status, response.read()
        except HTTPError as exc:
            return exc.code, exc.read()


class CompletionProxy(BaseHTTPRequestHandler):
    def __init__(self, complete, *args, **kwargs):
        self.complete = complete
        super().__init__(*args, **kwargs)

    def do_POST(self) -> None:
        if self.path != CHAT_PATH:
            self.send_error(404)
            return
        payload = self.rfile.read(int(self.headers["Content-Length"]))
        status, body = self.complete(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@app.function(image=replay_image, volumes=mounts, timeout=2700)
def replay() -> str:
    with tarfile.open(ROOT / "inputs/sparkpilot-replay.tar.gz") as archive:
        archive.extractall(WORKSPACE, filter="data")
    train = WORKSPACE.joinpath(*SERVICE_PACKAGE.split("."), "data", "sparkpilot_train.jsonl")
    if not train.is_file():
        raise FileNotFoundError(train)
    subprocess.run([sys.executable, "-m", EVALUATOR, "--help"], cwd=WORKSPACE, check=True, stdout=subprocess.DEVNULL)
    logs = ROOT / "logs" / f"teacher-replay-{uuid4().hex}"
    logs.mkdir(parents=True)
    out = logs / "episodes.jsonl"
    teacher = Teacher()
    model = teacher.ready.remote()
    with HTTPServer(("127.0.0.1", 0), partial(CompletionProxy, teacher.complete.remote)) as proxy:
        thread = Thread(target=proxy.serve_forever)
        thread.start()
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    EVALUATOR,
                    "--base-url",
                    f"http://127.0.0.1:{proxy.server_port}/v1",
                    "--model",
                    model,
                    "--dataset",
                    str(train),
                    "--limit",
                    str(SCENARIOS),
                    "--seed",
                    "23",
                    "--samples",
                    "1",
                    "--concurrency",
                    "1",
                    "--out",
                    str(out),
                ],
                cwd=WORKSPACE,
                check=True,
            )
        finally:
            proxy.shutdown()
            thread.join()
    summary = Path(f"{out}.summary.json")
    overall = json.loads(summary.read_text())["overall"]
    volume.commit()
    result = f"/{summary.relative_to(ROOT)}"
    if overall["episodes"] != SCENARIOS or overall["graded"] != SCENARIOS or not overall["success_rate"]:
        raise RuntimeError(f"Replay needs {SCENARIOS} graded episodes and at least one correct rerun. See {result}")
    return result


@app.local_entrypoint()
def main() -> None:
    print(f"Replay summary on sparkpilot-sft: {replay.remote()}")
