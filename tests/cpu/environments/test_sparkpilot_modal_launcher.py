#!/usr/bin/env python
"""The SparkPilot Modal launcher: importing it loads only the standard library, Modal and its own package. Loaded in
process under a stand-in for Modal against a one-commit repository, it refuses a bad run before it claims its output,
serves a Volume checkpoint read-only, stops the server however the run ends and keeps the results before it fails. The
training launcher refuses an sft with no --init, and its rows stage copies the recipe's base with no GPU."""

import ast
import contextlib
import copy
import functools
import hashlib
import http.client
import json
import re
import subprocess
import sys
import textwrap
import types
from pathlib import PurePosixPath
from unittest import mock

import pytest

from scripts.environments.sparkpilot import repository
from scripts.environments.sparkpilot.episode_run import (
    ACCEPTANCE_SCRIPT,
    BACKENDS,
    EPISODES_SCRIPT,
    EVAL_ROWS,
    SCRIPTED_SCRIPT,
    build_scripted_command,
)
from tests.common.import_probe import probe_imports
from tests.common.repo import REPO_ROOT, load_script_module

PACKAGE = "scripts.environments.sparkpilot"
LAUNCHER = f"{PACKAGE}.modal_episodes"
ROWS = [
    {"spark_job_id": "a|none|r0", "job": "a", "task": "failure", "fault": "none", "prompt": "Fix a."},
    {
        "spark_job_id": "a|kill_executors|r0",
        "job": "a",
        "task": "failure",
        "fault": "kill_executors",
        "prompt": "Fix a.",
    },
    {"spark_job_id": "b|none|r0", "job": "b", "task": "failure", "fault": "none", "prompt": "Fix b."},
]
DATASET_ROWS = [
    {"spark_job_id": "c|none|r0", "job": "c", "task": "failure", "fault": "none", "prompt": "Fix c."},
    {"spark_job_id": "c|none|r1", "job": "c", "task": "failure", "fault": "none", "prompt": "Fix c."},
    {
        "spark_job_id": "c|kill_executors|r0",
        "job": "c",
        "task": "failure",
        "fault": "kill_executors",
        "prompt": "Fix c.",
    },
]
TEMPLATE = "templates/chat.jinja"
TRAJECTORIES = '{"type": "meta"}\n{"type": "episode", "id": "a|none|r0"}\n'
REPORT = {"env_kwargs": {"backend": "live"}, "totals": {"closed_loop": 1}, "episodes": [{"id": "a|none|r0"}]}
SERVED = ("--policy", "served", "--model", "org/model")
VOLUME = "sparkpilot-sft"
CHECKPOINT = "/checkpoints/run/checkpoint-5"
VOLUME_SERVED = ("--policy", "served", "--model", CHECKPOINT, "--model_volume", VOLUME)
# A gathered checkpoint as an SFT run saves it, by the names of its files.
CHECKPOINT_FILES = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "model.safetensors.index.json",
)
EPISODES = ["python", EPISODES_SCRIPT, "--save_trajectories", "trajectories.jsonl"]
# A parser standing in for eval_env.py's, whose main leaves a file behind if it runs.
STAND_IN_SCRIPT = textwrap.dedent(
    """
    import argparse
    from pathlib import Path


    def parse_args():
        parser = argparse.ArgumentParser()
        parser.add_argument("--dataset", required=True)
        return parser.parse_args()


    def main():
        Path("main-ran").write_text("ran")


    if __name__ == "__main__":
        main()
    """
)


def _imports_modal(path) -> bool:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import) and any(alias.name.partition(".")[0] == "modal" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").partition(".")[0] == "modal":
            return True
    return False


def test_importing_the_launcher_loads_its_own_package_beside_the_standard_library_and_never_halo():
    loaded = probe_imports(LAUNCHER, stand_ins=["modal"])
    assert {LAUNCHER, f"{PACKAGE}.episode_run", f"{PACKAGE}.repository"} <= set(loaded), loaded
    foreign = [name for name in loaded if name != "scripts" and not name.startswith("scripts.")]
    assert not foreign, (
        f"importing {LAUNCHER} loads {foreign}: `modal run` imports it on a machine with Modal and no torch, so it "
        "and the modules it imports reach only the standard library and Modal; build what needs Halo into the "
        "command the container runs instead"
    )


def test_of_its_package_the_launchers_alone_import_modal():
    """The CPU tests import the package's other modules, and no test imports Modal."""
    importers = sorted(
        path.name for path in REPO_ROOT.joinpath(*PACKAGE.split(".")).glob("*.py") if _imports_modal(path)
    )
    assert importers == [f"{LAUNCHER.rpartition('.')[2]}.py", "modal_training.py"]


def test_the_launcher_holds_no_text_that_lists_it_as_a_halo_run_tool():
    source = REPO_ROOT.joinpath(*PACKAGE.split("."), f"{LAUNCHER.rpartition('.')[2]}.py").read_text(encoding="utf-8")
    assert "__main__" not in source, (
        "the halo CLI lists a script under scripts/ whose text holds __main__ as a `halo run` tool, and the launcher "
        "runs only under `modal run`: keep that text out of it, comments included"
    )


def _git(repo, *arguments: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")
    completed = subprocess.run(["git", "-C", str(repo), *identity, *arguments], check=True, capture_output=True)
    return completed.stdout.decode().strip()


def _commit(repo, files, message):
    for path, text in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_bytes(text.encode("utf-8"))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)


def _repo(path, files):
    path.mkdir()
    _git(path, "init", "-q")
    _commit(path, files, "one")
    return path


def _rows_file(rows):
    return "".join(f"{json.dumps(row)}\n" for row in rows)


def _keep_modal_options(**options):
    """A stand-in for ``app.function``: its decorator leaves the function as written, with ``options`` on it."""

    def decorate(function):
        function.modal_options = options
        return function

    return decorate


def _stand_in_modal(monkeypatch) -> mock.MagicMock:
    """A stand-in for Modal, in place for the test, whose decorators return each function as written,
    ``app.function``'s with the options it took on it."""
    modal = mock.MagicMock()
    modal.App.return_value.function.side_effect = _keep_modal_options
    modal.App.return_value.local_entrypoint.return_value = lambda function: function
    monkeypatch.setitem(sys.modules, "modal", modal)
    # Set here, so the setdefault a launcher runs at import leaves this process's environment as it was.
    monkeypatch.setenv("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    return modal


@pytest.fixture
def launcher(monkeypatch):
    """The launcher, loaded in process under :func:`_stand_in_modal`."""
    _stand_in_modal(monkeypatch)
    return load_script_module(f"{PACKAGE.replace('.', '/')}/modal_episodes.py", "sparkpilot_modal_episodes")


@pytest.fixture
def training(monkeypatch):
    """The training launcher, loaded in process under :func:`_stand_in_modal`, each Volume and Secret it looks up
    standing for its name."""
    modal = _stand_in_modal(monkeypatch)
    modal.Volume.from_name.side_effect = lambda name, **options: ("volume", name)
    modal.Secret.from_name.side_effect = lambda name: ("secret", name)
    return load_script_module(f"{PACKAGE.replace('.', '/')}/modal_training.py", "sparkpilot_modal_training")


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class _Server:
    """A stand-in for the GPU Sandbox: its output, a tunnel to its port, its exit code once ``returncode`` is set, from
    ``stop_at`` on, when Modal stops it, or once it is terminated, and the error each call raises once it is ``gone``."""

    def __init__(self, clock, port):
        self.clock, self.port = clock, port
        self.stdout, self.stderr = [], []
        self.returncode = None
        self.stop_at = None
        self.gone = None
        self.tunnel_seconds = 0.0
        self.tunnel_timeouts = []
        self.terminated = 0

    def tunnels(self, timeout):
        self.tunnel_timeouts.append(timeout)
        self.clock.now += self.tunnel_seconds
        return {self.port: types.SimpleNamespace(url="https://server.modal.host")}

    def poll(self):
        if self.gone is not None:
            raise self.gone
        if self.stop_at is not None and self.clock.now >= self.stop_at:
            return -9
        return self.returncode

    def terminate(self):
        self.terminated += 1
        if self.gone is not None:
            raise self.gone
        if self.returncode is None:
            self.returncode = -15


class _InlineThread:
    """A stand-in for threading.Thread that runs its target when started, so a reader of the server's output has
    taken all of it before the launcher goes on."""

    def __init__(self, target, args, daemon):
        self.target, self.args = target, args

    def start(self):
        self.target(*self.args)

    def join(self, timeout):
        pass


class _NotFoundError(Exception):
    """Stands in for the error Modal's client raises on a Volume or a path that does not exist."""


class _InvalidError(Exception):
    """Stands in for the error Modal's client raises on a name or a path it cannot take."""


class _Volume:
    """A stand-in for a Modal Volume by name, its files the paths ``world.volumes`` holds under that name, from the
    Volume's root as Modal's listings give them. Listing a file gives that file alone, listing a directory its entries,
    and a path ending in * is refused as a glob; a mount of the Volume names it and whether it is read-only."""

    def __init__(self, world, name):
        self.world, self.name = world, name

    def listdir(self, path):
        self.world.listed.append((self.name, path))
        if path.endswith("*"):
            raise _InvalidError(f"{path}: listdir takes no glob pattern")
        if self.name not in self.world.volumes:
            raise _NotFoundError(f"Volume '{self.name}' not found")
        files, listed = self.world.volumes[self.name], path.strip("/")
        if listed in files:
            return [types.SimpleNamespace(path=listed)]
        below = [file.removeprefix(f"{listed}/") for file in files if file.startswith(f"{listed}/")]
        if not below:
            raise _NotFoundError(f"No such file or directory: {path}")
        children = sorted({rest.partition("/")[0] for rest in below})
        return [types.SimpleNamespace(path=f"{listed}/{child}") for child in children]

    def with_mount_options(self, *, read_only):
        return ("mount of", self.name, "read-only" if read_only else "writable")


def _volume_named(world, name):
    """Modal's Volume lookup, which refuses a name Modal cannot hold before it looks for the Volume, in two sentences
    that each end with a period, as Modal's message does."""
    if not re.fullmatch(r"[\w.-]{1,64}", name, re.ASCII):
        raise _InvalidError(
            f"Invalid Volume name: '{name}'.\n\nNames may contain only alphanumeric characters, dashes, periods, and "
            f"underscores."
        )
    return _Volume(world, name)


class _World:
    """A launch against the repository ``repo``: each Modal call is recorded with the text of the run record it found
    in the output directory, and the server, its health checks and the episodes' result are stand-ins a test sets."""

    def __init__(self, launcher, repo, output_dir):
        self.launcher, self.repo, self.output_dir = launcher, repo, output_dir
        self.clock = _Clock()
        self.server = _Server(self.clock, launcher.PORT)
        self.failed_health_checks = 0
        self.health_error = OSError("connection refused")
        self.refusal = None
        self.result = {
            "trajectories": TRAJECTORIES,
            "report": REPORT,
            "acceptance_error": None,
            "verdict": 0,
            "java_version": 'openjdk version "17.0.21.1"',
            "pyspark_version": "4.1.4",
        }
        self.episodes_error = None
        self.server_exit_during_episodes = None
        self.server_gone_after_episodes = None
        self.create_seconds = 0.0
        self.volumes = {VOLUME: {f"{CHECKPOINT.lstrip('/')}/{name}" for name in CHECKPOINT_FILES}}
        self.listed = []
        self.calls = []

    def _note(self, name, *arguments):
        run_path = self.output_dir / "run.json"
        self.calls.append((name, run_path.read_text(encoding="utf-8") if run_path.exists() else None, arguments))

    def urlopen(self, url, timeout):
        if self.failed_health_checks:
            self.failed_health_checks -= 1
            raise self.health_error
        return contextlib.nullcontext()

    def create_sandbox(self, *command, **options):
        self._note("sandbox", command, options)
        self.clock.now += self.create_seconds
        return self.server

    def find_refusal(self, snapshot, command):
        self._note("parse", command)
        return self.refusal

    def run_episodes(self, snapshot, command, rows, api_key, timeout_s):
        self._note("episodes", command, rows, api_key, timeout_s)
        if self.episodes_error is not None:
            raise self.episodes_error
        self.server.returncode = self.server_exit_during_episodes
        self.server.gone = self.server_gone_after_episodes
        return copy.deepcopy(self.result)

    def run(self, *arguments, output_dir=None):
        self.launcher.main(*arguments, "--output_dir", str(output_dir or self.output_dir))

    def call(self, name):
        (arguments,) = [arguments for called, _, arguments in self.calls if called == name]
        return arguments

    def record(self):
        return json.loads((self.output_dir / "run.json").read_text(encoding="utf-8"))


@pytest.fixture
def world(launcher, monkeypatch, tmp_path):
    files = {path: "" for path in (EPISODES_SCRIPT, SCRIPTED_SCRIPT, ACCEPTANCE_SCRIPT)}
    files |= {EVAL_ROWS.as_posix(): _rows_file(ROWS), TEMPLATE: "{{ messages }}\n"}
    repo = _repo(tmp_path / "repo", files)
    for name in (
        "resolve_commit",
        "reject_missing_scripts",
        "reject_changed_files",
        "read_committed_file",
        "build_snapshot",
    ):
        monkeypatch.setattr(launcher, name, functools.partial(getattr(repository, name), repo=repo))
    world = _World(launcher, repo, tmp_path / "out")
    monkeypatch.setattr(launcher, "time", world.clock)
    monkeypatch.setattr(
        launcher, "urllib", types.SimpleNamespace(request=types.SimpleNamespace(urlopen=world.urlopen))
    )
    monkeypatch.setattr(launcher, "find_episodes_refusal", types.SimpleNamespace(remote=world.find_refusal))
    monkeypatch.setattr(launcher, "run_episodes", types.SimpleNamespace(remote=world.run_episodes))
    launcher.modal.Sandbox.create.side_effect = world.create_sandbox
    launcher.modal.Secret.from_name.side_effect = lambda name: ("secret", name)
    launcher.modal.Volume.from_name.side_effect = functools.partial(_volume_named, world)
    launcher.modal.exception.NotFoundError = _NotFoundError
    launcher.modal.exception.InvalidError = _InvalidError
    return world


def test_a_served_run_claims_its_directory_before_the_server_keeps_its_results_and_stops_the_server(world, capsys):
    head = _git(world.repo, "rev-parse", "HEAD")
    world.run(*SERVED, "--serve_args", "--max-num-seqs 2", "--episodes_args", "--temperature 0.2")
    assert [(name, claimed is not None) for name, claimed, _ in world.calls] == [
        ("parse", False),
        ("sandbox", True),
        ("episodes", True),
    ]
    for claimed in [json.loads(claimed) for _, claimed, _ in world.calls[1:]]:
        assert (claimed["commit"], claimed["model"], claimed["finished"]) == (head, "org/model", False)
    serve_command, options = world.call("sandbox")
    assert serve_command[:3] == ("vllm", "serve", "org/model")
    assert serve_command[-2:] == ("--max-num-seqs", "2")
    assert (options["timeout"], options["secrets"]) == (world.launcher.DEFAULT_SERVER_MINUTES * 60, [])
    command, rows, api_key, timeout_s = world.call("episodes")
    (parsed,) = world.call("parse")
    assert command[command.index("--base_url") + 1] == "https://server.modal.host/v1"
    assert [part for part in parsed if "server" not in part] == [part for part in command if "server" not in part]
    assert command[-2:] == ["--temperature", "0.2"]
    assert rows.decode("utf-8") == _rows_file([ROWS[0], ROWS[2]])
    assert options["env"]["VLLM_API_KEY"] == api_key
    assert timeout_s == world.launcher.DEFAULT_SERVER_MINUTES * 60 - world.launcher.CONTAINER_OVERHEAD_S
    assert world.server.terminated == 1

    assert (world.output_dir / "trajectories.jsonl").read_text(encoding="utf-8") == TRAJECTORIES
    assert json.loads((world.output_dir / "report.json").read_text(encoding="utf-8")) == REPORT
    record = world.record()
    assert record["finished"] is True
    assert record["spark_job_ids"] == [ROWS[0]["spark_job_id"], ROWS[2]["spark_job_id"]]
    assert (record["server_exit_code"], record["acceptance_error"], record["hf_secret"]) == (None, None, None)
    assert record["episodes_command"] == command
    assert api_key not in (world.output_dir / "run.json").read_text(encoding="utf-8")
    assert json.dumps(REPORT, indent=2) in capsys.readouterr().out


def test_the_server_reads_the_hf_secret_named_and_lives_up_to_the_longest_time_allowed(world):
    longest = world.launcher.MAX_SERVER_MINUTES
    world.run(*SERVED, "--hf_secret", "hf-token", "--server_minutes", str(longest))
    _, options = world.call("sandbox")
    assert (options["secrets"], options["timeout"]) == ([("secret", "hf-token")], longest * 60)
    assert world.record()["hf_secret"] == "hf-token"


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_backend_reaches_the_served_episodes_command_the_run_records(world, backend):
    world.run(*SERVED, "--backend", backend)
    for command in (world.call("parse")[0], world.call("episodes")[0]):
        assert json.loads(command[command.index("--env_kwargs") + 1]) == {"backend": backend}
    assert (world.record()["backend"], world.record()["replay_seed"]) == (backend, None)


@pytest.mark.parametrize("flags", [SERVED, ("--policy", "scripted")], ids=["served", "scripted"])
def test_a_replay_seed_reaches_the_episodes_env_kwargs_and_the_run_record(world, flags):
    world.run(*flags, "--backend", "replay", "--replay_seed", "2")
    commands = [world.call("episodes")[0], *([world.call("parse")[0]] if flags == SERVED else [])]
    for command in commands:
        assert json.loads(command[command.index("--env_kwargs") + 1]) == {"backend": "replay", "replay_seed": 2}
    assert world.record()["replay_seed"] == 2


def test_a_chat_template_ships_to_the_server_as_the_commit_stores_it(world):
    shipped = {}

    def add_local_file(path, remote_path, copy):
        shipped[remote_path] = path.read_bytes()
        return "image with the template"

    world.launcher.vllm_image.add_local_file.side_effect = add_local_file
    (world.repo / TEMPLATE).write_text("{{ uncommitted }}\n", encoding="utf-8")
    world.run(*SERVED, "--chat_template", TEMPLATE)
    serve_command, options = world.call("sandbox")
    remote_path = serve_command[serve_command.index("--chat-template") + 1]
    assert shipped == {remote_path: b"{{ messages }}\n"}
    assert options["image"] == "image with the template"
    assert world.record()["chat_template"] == TEMPLATE


@pytest.mark.parametrize("model", [CHECKPOINT, CHECKPOINT.lstrip("/")], ids=["leading /", "no leading /"])
def test_a_checkpoint_in_a_volume_is_served_from_its_read_only_mount_under_the_volumes_name_and_path(
    world, capsys, model
):
    """Its path is from the Volume's root, the leading / optional."""
    world.run("--policy", "served", "--model", model, "--model_volume", VOLUME)
    served_name = "sparkpilot-sft/checkpoints/run/checkpoint-5"
    assert world.listed == [(VOLUME, CHECKPOINT)]
    serve_command, options = world.call("sandbox")
    assert serve_command[:3] == ("vllm", "serve", "/model-volume/checkpoints/run/checkpoint-5")
    assert serve_command[serve_command.index("--served-model-name") + 1] == served_name
    assert options["volumes"] == {
        "/hf-cache": world.launcher.hf_cache,
        "/model-volume": ("mount of", VOLUME, "read-only"),
    }
    for command in (world.call("parse")[0], world.call("episodes")[0]):
        assert command[command.index("--model") + 1] == served_name
    assert f"{served_name} on one H100" in capsys.readouterr().out
    record = world.record()
    assert list(record)[:4] == ["commit", "policy", "model", "model_volume"]
    assert (record["model"], record["model_volume"], record["finished"]) == (model, VOLUME, True)


def test_a_hub_model_is_served_by_its_id_beside_the_hf_cache_alone_and_records_no_volume(world):
    world.run(*SERVED)
    serve_command, options = world.call("sandbox")
    assert serve_command[:3] == ("vllm", "serve", "org/model")
    assert serve_command[serve_command.index("--served-model-name") + 1] == "org/model"
    assert options["volumes"] == {"/hf-cache": world.launcher.hf_cache}
    assert world.listed == []
    record = world.record()
    assert list(record)[:4] == ["commit", "policy", "model", "model_volume"]
    assert (record["model"], record["model_volume"]) == ("org/model", None)


def test_a_flag_word_passed_through_takes_the_equals_form(world, capsys):
    with pytest.raises(SystemExit):
        world.run(*SERVED, "--serve_args", "--trust-remote-code")
    assert "--serve_args: expected one argument" in capsys.readouterr().err
    world.run(*SERVED, "--serve_args=--trust-remote-code")
    serve_command, _ = world.call("sandbox")
    assert serve_command[-1] == "--trust-remote-code"


def test_the_episodes_get_what_start_up_leaves_of_the_servers_life_and_none_is_refused(world):
    # Each failed health check waits 5 s: 11 leave 180 - 55 - 120 = 5 s of --server_minutes 3; 12 leave none.
    world.failed_health_checks = 11
    world.run(*SERVED, "--server_minutes", "3")
    assert world.call("episodes")[-1] == 5
    assert world.record()["server_startup_seconds"] == 55

    world.calls, world.failed_health_checks = [], 12
    world.server.terminated, world.server.returncode = 0, None
    with pytest.raises(RuntimeError, match="leaves the episodes no time of --server_minutes 3: raise"):
        world.run(*SERVED, "--server_minutes", "3", output_dir=world.output_dir / "second")
    assert [name for name, _, _ in world.calls] == ["parse", "sandbox"]
    assert world.server.terminated == 1


def test_a_server_that_exits_before_it_is_healthy_is_stopped_and_raised_with_its_output(world):
    world.server.returncode = 3
    world.server.stdout = ["loading weights\n"]
    world.server.stderr = ["CUDA out of memory\n"]
    with pytest.raises(RuntimeError, match="exited with 3 before it was healthy:\n") as raised:
        world.run(*SERVED)
    assert {"loading weights", "CUDA out of memory"} <= set(str(raised.value).splitlines())
    assert world.server.terminated == 1
    assert [name for name, _, _ in world.calls] == ["parse", "sandbox"]
    assert world.record()["finished"] is False
    assert not (world.output_dir / "trajectories.jsonl").exists()


def test_the_servers_start_up_time_counts_from_its_creation_and_a_response_that_is_no_http_is_not_ready(world):
    created = world.clock.now
    world.server.tunnel_seconds = 1000
    world.failed_health_checks = 10**6
    world.health_error = http.client.BadStatusLine("")
    with pytest.raises(RuntimeError, match=f"not healthy after {world.launcher.SERVER_STARTUP_TIMEOUT_S} s"):
        world.run(*SERVED)
    assert world.server.tunnel_timeouts == [world.launcher.SERVER_STARTUP_TIMEOUT_S]
    assert 0 <= world.clock.now - created - world.launcher.SERVER_STARTUP_TIMEOUT_S < 5
    assert world.server.terminated == 1


@pytest.mark.parametrize("stopped_after", [None, 181])
def test_a_server_not_healthy_when_its_life_ends_is_raised_naming_server_minutes_with_its_output(
    world, monkeypatch, stopped_after
):
    """Its life, here shorter than the start-up time allowed, counts from before the call that creates it, which
    takes 7 s. Modal counts it from within that call, so it stops the server no sooner than the launcher's count ends:
    an exit then, as at 181 s, is no crash of the server's own. The error carries the output read by then: these
    readers take it as they start, since the launcher does not wait for them here."""
    monkeypatch.setattr(world.launcher, "threading", types.SimpleNamespace(Thread=_InlineThread))
    world.server.stdout = ["downloading weights\n"]
    world.server.stderr = ["loading safetensors checkpoint shards\n"]
    start = world.clock.now
    world.create_seconds = 7
    world.server.stop_at = None if stopped_after is None else start + stopped_after
    world.failed_health_checks = 10**6
    with pytest.raises(
        RuntimeError, match="not healthy by the end of its --server_minutes 3, when Modal stops it"
    ) as raised:
        world.run(*SERVED, "--server_minutes", "3")
    assert {"downloading weights", "loading safetensors checkpoint shards"} <= set(str(raised.value).splitlines())
    assert world.server.tunnel_timeouts == [3 * 60 - 7]
    assert 0 <= world.clock.now - start - 3 * 60 < 5
    assert world.server.terminated == 1


def test_episodes_that_fail_still_stop_the_server(world):
    world.episodes_error = RuntimeError("eval_env.py exited with 1")
    with pytest.raises(RuntimeError, match="exited with 1"):
        world.run(*SERVED)
    assert world.server.terminated == 1
    assert world.record()["finished"] is False


def test_the_results_are_kept_when_the_sandbox_is_gone_after_the_episodes(world):
    """Asking it for its exit code and stopping it both raise: neither loses the results, and the code is unknown."""
    world.server_gone_after_episodes = RuntimeError("the sandbox is already gone")
    world.run(*SERVED)
    assert world.server.terminated == 1
    record = world.record()
    assert (record["finished"], record["server_exit_code"]) == (True, None)
    assert (world.output_dir / "trajectories.jsonl").exists() and (world.output_dir / "report.json").exists()


def test_a_server_that_died_during_the_episodes_fails_the_run_after_its_results_are_kept(world):
    world.server_exit_during_episodes = 137
    with pytest.raises(
        SystemExit, match="exited with 137 before the episodes ended, so no request after that was answered"
    ):
        world.run(*SERVED)
    record = world.record()
    assert (record["finished"], record["server_exit_code"]) == (True, 137)
    assert (world.output_dir / "trajectories.jsonl").exists() and (world.output_dir / "report.json").exists()


def test_the_run_exits_with_the_checks_code_after_its_results_are_kept(world):
    world.result["verdict"] = 1
    with pytest.raises(SystemExit) as exited:
        world.run(*SERVED)
    assert exited.value.code == 1
    assert world.record()["finished"] is True
    assert json.loads((world.output_dir / "report.json").read_text(encoding="utf-8")) == REPORT


@pytest.mark.parametrize(
    ("arguments", "spark_job_ids"),
    [
        (SERVED, [ROWS[0]["spark_job_id"], ROWS[2]["spark_job_id"]]),
        (("--policy", "scripted", "--rows_per_job", "1"), [ROWS[0]["spark_job_id"], ROWS[2]["spark_job_id"]]),
        (("--policy", "scripted"), None),
    ],
    ids=["served", "scripted rows per job", "scripted"],
)
def test_a_check_that_wrote_no_report_fails_the_run_and_keeps_the_trajectories(world, arguments, spark_job_ids):
    """A scripted run's rows come from its report when the scripted command selects them, so such a run whose check
    wrote none records no rows."""
    world.result |= {"report": None, "acceptance_error": "acceptance.py exited with 1:\nValueError", "verdict": 1}
    with pytest.raises(SystemExit, match="wrote no report: acceptance.py exited with 1:\nValueError"):
        world.run(*arguments)
    assert (world.output_dir / "trajectories.jsonl").read_text(encoding="utf-8") == TRAJECTORIES
    assert not (world.output_dir / "report.json").exists()
    record = world.record()
    assert (record["finished"], record["acceptance_error"]) == (True, "acceptance.py exited with 1:\nValueError")
    assert record["spark_job_ids"] == spark_job_ids


def test_a_run_whose_server_died_and_whose_check_wrote_no_report_fails_naming_both(world):
    world.server_exit_during_episodes = 137
    world.result |= {"report": None, "acceptance_error": "acceptance.py exited with 1:\nValueError", "verdict": 1}
    with pytest.raises(SystemExit) as exited:
        world.run(*SERVED)
    assert "the vLLM server exited with 137 before the episodes ended" in exited.value.code
    assert "the acceptance check wrote no report: acceptance.py exited with 1:\nValueError" in exited.value.code
    assert world.record()["finished"] is True


def test_an_episodes_command_its_scripts_parser_refuses_claims_nothing_so_the_fixed_one_reruns_there(world, capsys):
    world.refusal = "eval_env.py: error: unrecognized arguments: --bogus"
    with pytest.raises(SystemExit) as exited:
        world.run(*SERVED, "--episodes_args=--bogus")
    assert exited.value.code == 2
    assert f"refuses the episodes command:\n{world.refusal}" in capsys.readouterr().err
    assert [name for name, _, _ in world.calls] == ["parse"]
    assert not (world.output_dir / "run.json").exists()

    world.refusal = None
    world.run(*SERVED)
    assert world.record()["finished"] is True


@pytest.mark.parametrize(
    ("flags", "given"),
    [
        ((), {}),
        (("--num_examples", "2"), {"num_examples": 2}),
        (
            ("--scripted_policy", "rules", "--start", "any", "--num_examples", "0"),
            {"policy": "rules", "start": "any", "num_examples": 0},
        ),
    ],
)
def test_a_scripted_run_claims_its_directory_before_it_plays_the_scripted_command_with_no_server(world, flags, given):
    """The claim already records the command and its time, and the finished record keeps all the claim held."""
    world.run("--policy", "scripted", *flags, "--backend", "replay")
    ((name, claimed, _),) = world.calls
    claimed = json.loads(claimed)
    command, rows, api_key, timeout_s = world.call("episodes")
    trajectories = world.launcher.RUN_DIR / world.launcher.TRAJECTORIES_FILE
    assert command == build_scripted_command(trajectories, env_kwargs={"backend": "replay"}, **given)
    assert (rows, api_key, timeout_s) == (None, None, world.launcher.DEFAULT_SCRIPTED_MINUTES * 60)
    assert (name, claimed["policy"], claimed["finished"]) == ("episodes", "scripted", False)
    assert (claimed["episodes_command"], claimed["scripted_minutes"]) == (
        command,
        world.launcher.DEFAULT_SCRIPTED_MINUTES,
    )
    record = world.record()
    assert {key: record[key] for key in claimed} == claimed | {"finished": True}
    assert record["server_image"] is None
    assert record["spark_job_ids"] == [episode["id"] for episode in REPORT["episodes"]]


@pytest.mark.parametrize(
    ("flags", "policy"), [((), None), (("--scripted_policy", "rules"), "rules")], ids=["default policy", "rules"]
)
def test_a_scripted_run_by_rows_per_job_plays_the_rows_a_served_run_would_from_the_commit(world, flags, policy):
    """Each job's first rows with no injected fault in the commit's eval rows, not the working tree's, shipped as the
    run's rows file and each played, whatever it starts from."""
    _commit(world.repo, {EVAL_ROWS.as_posix(): _rows_file([*ROWS, {**ROWS[0], "spark_job_id": "a|none|r1"}])}, "rows")
    (world.repo / EVAL_ROWS).write_text(_rows_file(ROWS[2:]), encoding="utf-8")
    world.run("--policy", "scripted", "--rows_per_job", "1", *flags, "--backend", "replay")
    ((name, claimed, _),) = world.calls
    command, rows, api_key, timeout_s = world.call("episodes")
    run_dir = world.launcher.RUN_DIR
    assert command == build_scripted_command(
        run_dir / world.launcher.TRAJECTORIES_FILE,
        env_kwargs={"backend": "replay"},
        policy=policy,
        start="any",
        num_examples=0,
        dataset=run_dir / world.launcher.ROWS_FILE,
    )
    assert rows.decode("utf-8") == _rows_file([ROWS[0], ROWS[2]])
    assert (api_key, timeout_s) == (None, world.launcher.DEFAULT_SCRIPTED_MINUTES * 60)
    assert (name, json.loads(claimed)["episodes_command"]) == ("episodes", command)
    record = world.record()
    assert (record["episodes_command"], record["finished"]) == (command, True)
    assert record["spark_job_ids"] == [ROWS[0]["spark_job_id"], ROWS[2]["spark_job_id"]]


@pytest.mark.parametrize("longest", [False, True], ids=["1", "MAX_SCRIPTED_MINUTES"])
def test_the_scripted_episodes_run_up_to_the_minutes_given_from_1_to_the_longest_allowed_which_the_run_record_keeps(
    world, longest
):
    minutes = world.launcher.MAX_SCRIPTED_MINUTES if longest else 1
    world.run("--policy", "scripted", "--scripted_minutes", str(minutes))
    command, _, _, timeout_s = world.call("episodes")
    trajectories = world.launcher.RUN_DIR / world.launcher.TRAJECTORIES_FILE
    assert command == build_scripted_command(trajectories, env_kwargs={"backend": "live"})
    assert timeout_s == minutes * 60
    assert world.record()["scripted_minutes"] == minutes


def test_scripted_episodes_that_fail_leave_the_claimed_record_naming_the_command_and_its_minutes(world):
    world.episodes_error = RuntimeError("scripted_episodes.py exited with 1")
    with pytest.raises(RuntimeError, match="exited with 1"):
        world.run("--policy", "scripted", "--scripted_minutes", "7")
    command, _, _, _ = world.call("episodes")
    record = world.record()
    assert (record["finished"], record["episodes_command"], record["scripted_minutes"]) == (False, command, 7)
    assert not (world.output_dir / "trajectories.jsonl").exists()


def test_the_episodes_container_outlives_the_longest_episodes_by_its_overhead(launcher):
    """Modal's limit on the container leaves the check its time after episodes given the longest time either policy
    allows."""
    longest = max(launcher.MAX_SERVER_MINUTES, launcher.MAX_SCRIPTED_MINUTES) * 60
    assert launcher.run_episodes.modal_options["timeout"] == longest + launcher.CONTAINER_OVERHEAD_S


def _change_the_launchers_directory(world):
    (world.repo / PurePosixPath(*PACKAGE.split(".")) / "extra.py").write_text("", encoding="utf-8")


def _drop_the_check(world):
    _git(world.repo, "rm", "-q", ACCEPTANCE_SCRIPT)
    _git(world.repo, "commit", "-q", "-m", "drop the check")


def _drop_a_rows_fault(world):
    row = {key: value for key, value in ROWS[0].items() if key != "fault"}
    _commit(world.repo, {EVAL_ROWS.as_posix(): _rows_file([row])}, "rows")


def _hold_a_run(world):
    world.output_dir.mkdir()
    (world.output_dir / "run.json").write_text("another run\n", encoding="utf-8")


def _make_the_output_dir_a_file(world):
    world.output_dir.write_text("", encoding="utf-8")


def _drop_the_checkpoints_config(world):
    world.volumes[VOLUME].remove(f"{CHECKPOINT.lstrip('/')}/config.json")


def _hold_a_directory_whose_one_file_bears_its_name(world):
    world.volumes[VOLUME].add("checkpoints/run/checkpoint-6/checkpoint-6")


@pytest.mark.parametrize(
    ("arguments", "prepare", "refusal"),
    [
        ((*SERVED, "--num_examples", "2"), None, "--num_examples: not a flag of --policy served"),
        ((*SERVED, "--scripted_policy", "rules"), None, "--scripted_policy: not a flag of --policy served"),
        ((*SERVED, "--start", "any"), None, "--start: not a flag of --policy served"),
        ((*SERVED, "--scripted_minutes", "90"), None, "--scripted_minutes: not a flag of --policy served"),
        (("--policy", "scripted", "--scripted_policy", "model"), None, "--scripted_policy: invalid choice: 'model'"),
        (("--policy", "scripted", "--start", "config"), None, "--start: invalid choice: 'config'"),
        (("--policy", "scripted", "--model", "m"), None, "--model: not a flag of --policy scripted"),
        (("--policy", "served"), None, "--policy served needs --model"),
        ((*SERVED, "--max_model_len", "4096"), None, "--max_model_len 4096: a turn may generate 4096 tokens"),
        ((*SERVED, "--server_minutes", "2"), None, "--server_minutes 2: the server lives from 3 to 240 minutes"),
        ((*SERVED, "--server_minutes", "241"), None, "--server_minutes 241: the server lives from 3 to 240"),
        (
            ("--policy", "scripted", "--scripted_minutes", "0"),
            None,
            "--scripted_minutes 0: the scripted episodes run from 1 to 240 minutes",
        ),
        (
            ("--policy", "scripted", "--scripted_minutes", "241"),
            None,
            "--scripted_minutes 241: the scripted episodes run from 1 to 240 minutes",
        ),
        (("--policy", "scripted", "--num_examples", "-1"), None, "--num_examples -1: pass how many eval rows to play"),
        ((*SERVED, "--replay_seed", "1"), None, "--replay_seed 1: only --backend replay returns recorded runs"),
        (("--policy", "scripted", "--commit", "no-such-ref"), None, "--commit no-such-ref names no commit"),
        (SERVED, _drop_the_check, f"holds no {ACCEPTANCE_SCRIPT}: pass a --commit holding every script"),
        (SERVED, _change_the_launchers_directory, "differs from commit"),
        (SERVED, _hold_a_run, "already holds run.json: name a new directory"),
        (SERVED, _make_the_output_dir_a_file, "names a file: name a directory"),
        ((*SERVED, "--serve_args", "--port 9000"), None, "--serve_args --port: the run is wired"),
        ((*SERVED, "--episodes_args", "--save elsewhere.jsonl"), None, "--episodes_args --save: the run is wired"),
        ((*SERVED, "--chat_template", "missing.jinja"), None, "holds no file missing.jinja"),
        (
            (*SERVED, "--rows_per_job", "2"),
            None,
            "with no injected fault for a (failure), b (failure); pass a smaller",
        ),
        (SERVED, _drop_a_rows_fault, "holds no fault: an eval row names its spark_job_id, job and fault"),
        (
            ("--policy", "scripted", "--rows_per_job", "2"),
            None,
            "with no injected fault for a (failure), b (failure); pass a smaller",
        ),
        (("--policy", "scripted", "--rows_per_job", "0"), None, "--rows_per_job 0: a run plays at least one row"),
        (
            ("--policy", "scripted", "--rows_per_job", "1", "--start", "any"),
            None,
            "--rows_per_job selects the rows a scripted run plays, as it does a served run's, in place of --start and "
            "--num_examples: pass it or them",
        ),
        (
            ("--policy", "scripted", "--num_examples", "0", "--rows_per_job", "1"),
            None,
            "--rows_per_job selects the rows a scripted run plays",
        ),
        (("--policy", "scripted", "--model_volume", VOLUME), None, "--model_volume: not a flag of --policy scripted"),
        (
            ("--policy", "served", "--model", CHECKPOINT),
            None,
            f"--model {CHECKPOINT} is no Hub id, which is <name> or <org>/<name>: for a checkpoint in a Modal Volume "
            f"pass --model_volume naming the Volume",
        ),
        (
            ("--policy", "served", "--model", "checkpoints/run/checkpoint-5"),
            None,
            "--model checkpoints/run/checkpoint-5 is no Hub id, which is <name> or <org>/<name>",
        ),
        (
            ("--policy", "served", "--model", "C:/Program Files/Git/checkpoints/run/checkpoint-5"),
            None,
            "--model C:/Program Files/Git/checkpoints/run/checkpoint-5 is no Hub id",
        ),
        (
            (*VOLUME_SERVED[:-1], "sparkpilot-hf-cache"),
            None,
            "--model_volume sparkpilot-hf-cache is the Volume the server keeps its Hub downloads in, mounted writable "
            "at /hf-cache: keep checkpoints in a Volume of their own",
        ),
        (
            ("--policy", "served", "--model", "C:/Program Files/Git/checkpoints/run", "--model_volume", VOLUME),
            None,
            "this is a Windows path, as Git Bash makes of an argument that starts with /: write it with / between its "
            "directories and without its leading /",
        ),
        (
            ("--policy", "served", "--model", "checkpoints//checkpoint-5", "--model_volume", VOLUME),
            None,
            "--model checkpoints//checkpoint-5: its path in the Volume holds an empty segment",
        ),
        (
            ("--policy", "served", "--model", "checkpoints/../checkpoint-5", "--model_volume", VOLUME),
            None,
            "--model checkpoints/../checkpoint-5: its path in the Volume holds a . or .. segment",
        ),
        (
            VOLUME_SERVED,
            _drop_the_checkpoints_config,
            f"--model {CHECKPOINT} in the Modal Volume {VOLUME} holds no config.json: pass the directory of a "
            f"gathered checkpoint",
        ),
        (
            (*VOLUME_SERVED[:-1], "sparkpilot-missing"),
            None,
            f"--model {CHECKPOINT} in the Modal Volume sparkpilot-missing: Volume 'sparkpilot-missing' not found. "
            f"Pass --model_volume a Volume that exists and --model the path of a checkpoint directory in it",
        ),
        (
            (*VOLUME_SERVED[:-1], "sparkpilot sft"),
            None,
            f"--model {CHECKPOINT} in the Modal Volume sparkpilot sft: Invalid Volume name: 'sparkpilot sft'.\n\nNames "
            f"may contain only alphanumeric characters, dashes, periods, and underscores. Pass --model_volume a Volume "
            f"that exists",
        ),
        (
            ("--policy", "served", "--model", "checkpoints/run/*", "--model_volume", VOLUME),
            None,
            f"--model checkpoints/run/* in the Modal Volume {VOLUME}: /checkpoints/run/*: listdir takes no glob",
        ),
        (
            ("--policy", "served", "--model", "/checkpoints/run/checkpoint-6", "--model_volume", VOLUME),
            None,
            f"--model /checkpoints/run/checkpoint-6 in the Modal Volume {VOLUME}: No such file or directory",
        ),
        (
            ("--policy", "served", "--model", f"{CHECKPOINT}/config.json", "--model_volume", VOLUME),
            None,
            f"--model {CHECKPOINT}/config.json is a file of the Modal Volume {VOLUME}, not a directory: pass the "
            f"path of the checkpoint directory",
        ),
        (
            ("--policy", "served", "--model", f"{CHECKPOINT.lstrip('/')}/config.json", "--model_volume", VOLUME),
            None,
            f"--model {CHECKPOINT.lstrip('/')}/config.json is a file of the Modal Volume {VOLUME}, not a directory",
        ),
        (
            ("--policy", "served", "--model", "checkpoints/run/checkpoint-6", "--model_volume", VOLUME),
            _hold_a_directory_whose_one_file_bears_its_name,
            f"--model checkpoints/run/checkpoint-6 in the Modal Volume {VOLUME} holds no config.json, "
            f"tokenizer_config.json, *.safetensors weights: pass the directory of a gathered checkpoint",
        ),
    ],
)
def test_a_refused_run_starts_nothing_on_modal_and_leaves_no_run_record(world, capsys, arguments, prepare, refusal):
    if prepare is not None:
        prepare(world)
    run_path = world.output_dir / "run.json"
    before = run_path.read_text(encoding="utf-8") if run_path.exists() else None
    with pytest.raises(SystemExit) as exited:
        world.run(*arguments)
    assert exited.value.code == 2
    assert refusal in capsys.readouterr().err
    assert world.calls == []
    assert (run_path.read_text(encoding="utf-8") if run_path.exists() else None) == before


def test_an_output_directory_inside_the_repository_is_refused(world, capsys):
    with pytest.raises(SystemExit):
        world.run(*SERVED, output_dir=REPO_ROOT / "sparkpilot-run")
    assert "lies inside the repository" in capsys.readouterr().err
    assert world.calls == []


def test_the_run_record_is_claimed_exclusively_so_a_run_that_got_there_first_keeps_it(world, monkeypatch):
    """Another run claims the directory after this one's preflight: this one stops before its server starts."""
    monkeypatch.setattr(world.launcher, "reject_output_dir", lambda output_dir, outputs: None)
    _hold_a_run(world)
    with pytest.raises(FileExistsError):
        world.run(*SERVED)
    assert [name for name, _, _ in world.calls] == ["parse"]
    assert (world.output_dir / "run.json").read_text(encoding="utf-8") == "another run\n"


class _Container:
    """The commands the episodes container runs, answered in place of running them: Java's version, the episodes,
    which write their trajectories unless they run past their time or fail, and the check, which writes its report
    and exits with its ``verdict`` unless told not to report."""

    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.episodes_outcome = 0
        self.reports = True
        self.verdict = 0
        self.commands = []

    def run(self, command, **options):
        self.commands.append((command, options))
        if command[0] == "java":
            return subprocess.CompletedProcess(command, 0, "", 'openjdk version "17.0.21.1"\nOpenJDK Runtime\n')
        if command[1] == ACCEPTANCE_SCRIPT:
            if not self.reports:
                return subprocess.CompletedProcess(command, 1, "", "Traceback (most recent call last):\nValueError\n")
            (self.run_dir / "report.json").write_text(json.dumps(REPORT), encoding="utf-8")
            return subprocess.CompletedProcess(command, self.verdict, "", "")
        if self.episodes_outcome == "timeout":
            raise subprocess.TimeoutExpired(command, options["timeout"])
        (self.run_dir / "trajectories.jsonl").write_text(TRAJECTORIES, encoding="utf-8")
        return subprocess.CompletedProcess(command, self.episodes_outcome)


@pytest.fixture
def container(launcher, monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    container = _Container(run_dir)
    monkeypatch.setattr(launcher, "RUN_DIR", PurePosixPath(run_dir.as_posix()))
    monkeypatch.setattr(launcher, "WORKSPACE", tmp_path / "workspace")
    monkeypatch.setattr(launcher, "unpack_snapshot", lambda snapshot, workspace: None)
    monkeypatch.setattr(
        launcher, "subprocess", types.SimpleNamespace(run=container.run, TimeoutExpired=subprocess.TimeoutExpired)
    )
    monkeypatch.setattr(
        launcher, "importlib", types.SimpleNamespace(metadata=types.SimpleNamespace(version=lambda name: "4.1.4"))
    )
    return container


def test_the_episodes_container_returns_the_trajectories_and_the_report_the_check_wrote(launcher, container):
    result = launcher.run_episodes(b"snapshot", EPISODES, b"rows\n", "key", 30.0)
    assert result == {
        "trajectories": TRAJECTORIES,
        "report": REPORT,
        "acceptance_error": None,
        "verdict": 0,
        "java_version": 'openjdk version "17.0.21.1"',
        "pyspark_version": "4.1.4",
    }
    assert (container.run_dir / launcher.ROWS_FILE).read_bytes() == b"rows\n"
    episodes, options = container.commands[1]
    assert (episodes, options["timeout"], options["env"]["VLLM_API_KEY"]) == (EPISODES, 30.0, "key")


def test_the_episodes_container_returns_the_trajectories_when_the_check_wrote_no_report(launcher, container):
    container.reports = False
    result = launcher.run_episodes(b"snapshot", EPISODES, None, None, 30.0)
    assert (result["trajectories"], result["report"], result["verdict"]) == (TRAJECTORIES, None, 1)
    assert f"{ACCEPTANCE_SCRIPT} --trajectories" in result["acceptance_error"]
    assert result["acceptance_error"].endswith("exited with 1:\nTraceback (most recent call last):\nValueError")
    assert not (container.run_dir / launcher.ROWS_FILE).exists()


def test_the_episodes_container_returns_the_report_and_the_checks_code_when_no_episode_closed_the_loop(
    launcher, container
):
    container.verdict = 1
    result = launcher.run_episodes(b"snapshot", EPISODES, None, None, 30.0)
    assert (result["trajectories"], result["report"], result["acceptance_error"]) == (TRAJECTORIES, REPORT, None)
    assert result["verdict"] == 1


def test_episodes_that_run_past_their_time_raise_naming_the_flags_that_give_them_more(launcher, container):
    container.episodes_outcome = "timeout"
    stopped = "ran past its 30 s and was stopped. It writes its trajectories only once"
    with pytest.raises(RuntimeError, match=stopped) as raised:
        launcher.run_episodes(b"snapshot", EPISODES, None, None, 30.0)
    assert "raise --server_minutes or lower --rows_per_job (--policy served)" in str(raised.value)
    scripted = (
        "raise --scripted_minutes or play fewer rows with a positive --num_examples or a lower --rows_per_job "
        "(--policy scripted)"
    )
    assert scripted in str(raised.value)
    assert [command[1] for command, _ in container.commands] == ["-version", EPISODES_SCRIPT]


def test_episodes_that_fail_raise_before_the_check_runs(launcher, container):
    container.episodes_outcome = 2
    with pytest.raises(RuntimeError, match="exited with 2; its output is above"):
        launcher.run_episodes(b"snapshot", EPISODES, None, None, 30.0)
    assert [command[1] for command, _ in container.commands] == ["-version", EPISODES_SCRIPT]


def test_the_episodes_command_is_checked_by_its_scripts_own_parser_which_alone_runs(launcher, monkeypatch, tmp_path):
    repo = _repo(tmp_path / "repo", {"stand_in.py": STAND_IN_SCRIPT})
    snapshot = repository.build_snapshot(repository.resolve_commit("HEAD", repo), repo)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(launcher, "WORKSPACE", workspace)
    script = [sys.executable, "stand_in.py"]
    assert launcher.find_episodes_refusal(snapshot, [*script, "--dataset", "rows.jsonl"]) is None
    refusal = launcher.find_episodes_refusal(snapshot, [*script, "--dataset", "rows.jsonl", "--bogus"])
    assert "error: unrecognized arguments: --bogus" in refusal
    assert "usage:" in launcher.find_episodes_refusal(snapshot, [*script, "-h"])
    assert not (workspace / "main-ran").exists()


def _dataset_file(world, text=None):
    path = world.repo.parent / "held_out.jsonl"
    path.write_text(_rows_file(DATASET_ROWS) if text is None else text, encoding="utf-8")
    return path


@pytest.mark.parametrize("flags", [SERVED, ("--policy", "scripted")], ids=["served", "scripted"])
def test_a_dataset_file_replaces_the_commits_eval_rows_and_the_record_names_it_with_its_hash(world, flags):
    path = _dataset_file(world)
    world.run(*flags, "--dataset", str(path), "--rows_per_job", "2")
    _, rows, _, _ = world.call("episodes")
    assert rows.decode("utf-8") == _rows_file(DATASET_ROWS[:2])
    record = world.record()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["dataset"] == {"path": path.resolve().as_posix(), "rows": 3, "sha256": digest}
    assert record["spark_job_ids"] == ["c|none|r0", "c|none|r1"]


def test_a_run_on_the_commits_eval_rows_records_no_dataset(world):
    world.run(*SERVED)
    assert world.record()["dataset"] is None


def test_a_scripted_run_on_a_dataset_file_ships_every_row_for_start_and_num_examples_to_select_among(world):
    path = _dataset_file(world)
    world.run("--policy", "scripted", "--dataset", str(path), "--start", "fault", "--num_examples", "1")
    command, rows, _, _ = world.call("episodes")
    run_dir = world.launcher.RUN_DIR
    assert command == build_scripted_command(
        run_dir / world.launcher.TRAJECTORIES_FILE,
        env_kwargs={"backend": "live"},
        start="fault",
        num_examples=1,
        dataset=run_dir / world.launcher.ROWS_FILE,
    )
    assert rows.decode("utf-8") == _rows_file(DATASET_ROWS)
    assert world.record()["spark_job_ids"] == [episode["id"] for episode in REPORT["episodes"]]


def test_a_scripted_run_on_a_dataset_file_with_no_selection_flag_leaves_the_selection_to_the_scripted_command(world):
    path = _dataset_file(world)
    world.run("--policy", "scripted", "--dataset", str(path))
    command, rows, _, _ = world.call("episodes")
    run_dir = world.launcher.RUN_DIR
    trajectories = run_dir / world.launcher.TRAJECTORIES_FILE
    assert command == build_scripted_command(
        trajectories, env_kwargs={"backend": "live"}, dataset=run_dir / world.launcher.ROWS_FILE
    )
    assert rows.decode("utf-8") == _rows_file(DATASET_ROWS)


@pytest.mark.parametrize("flags", [SERVED, ("--policy", "scripted")], ids=["served", "scripted"])
@pytest.mark.parametrize(
    ("text", "refusal"),
    [
        ('{"spark_job_id": "c|none|r0", "job": "c", "fault": "none"}\n[1, 2]\n', "line 2 of --dataset"),
        ("", "holds no eval row"),
        ('{"spark_job_id": "c|none|r0", "job": "c"}\n', "holds no fault: an eval row names its spark_job_id"),
        ('{"job": "c", "fault": "none"}\n', "line 1 of --dataset"),
        (_rows_file([DATASET_ROWS[0], DATASET_ROWS[0]]), "line 2 of --dataset"),
    ],
    ids=["no object", "empty", "no fault", "no spark_job_id", "a repeated spark_job_id"],
)
def test_a_dataset_file_that_holds_no_eval_rows_is_refused_before_anything_starts(world, capsys, flags, text, refusal):
    path = _dataset_file(world, text)
    with pytest.raises(SystemExit) as exited:
        world.run(*flags, "--dataset", str(path))
    assert exited.value.code == 2
    assert refusal in capsys.readouterr().err
    assert world.calls == []
    assert not (world.output_dir / "run.json").exists()


def _make_a_directory(path):
    path.mkdir()


def _write_no_utf8(path):
    path.write_bytes(b"\xff\xfe")


@pytest.mark.parametrize(
    ("prepare", "refusal"),
    [
        (None, "No such file or directory: pass a JSONL file of eval rows"),
        (_make_a_directory, "Is a directory: pass a JSONL file of eval rows"),
        (_write_no_utf8, "invalid start byte at byte 0: pass a UTF-8 JSONL file of eval rows"),
    ],
    ids=["missing", "a directory", "no UTF-8"],
)
def test_a_dataset_that_is_no_readable_utf8_file_is_refused_naming_the_flag_and_what_to_pass(
    world, capsys, prepare, refusal
):
    path = world.repo.parent / "held_out.jsonl"
    if prepare is not None:
        prepare(path)
    with pytest.raises(SystemExit) as exited:
        world.run(*SERVED, "--dataset", str(path))
    assert exited.value.code == 2
    assert f"--dataset {path}: {refusal}" in capsys.readouterr().err
    assert world.calls == []


def test_the_rows_stage_runs_with_no_gpu_beside_the_hub_cache_and_the_hf_secret(training):
    options = training.copy_rows.modal_options
    assert "gpu" not in options
    assert options["volumes"] == {
        "/runs": ("volume", training.RUNS_VOLUME),
        "/hf-cache": ("volume", training.HF_CACHE_VOLUME),
    }
    assert options["secrets"] == [("secret", training.HF_SECRET)]


def _rows_launch(training, monkeypatch, repo_root, recipe_text) -> list[tuple]:
    """Points the training launcher at a repository whose one commit holds ``recipe_text`` as the SFT recipe, the
    working tree's copy naming another base; returns the list each call of the rows stage's Modal function lands in."""
    recipe = training.RECIPES["sft"]
    repo = _repo(repo_root, {recipe: recipe_text})
    (repo / recipe).write_text("model_name_or_path: org/uncommitted-base\n", encoding="utf-8")
    for name in ("resolve_commit", "reject_changed_files", "read_committed_file", "build_snapshot"):
        monkeypatch.setattr(training, name, functools.partial(getattr(repository, name), repo=repo))
    calls = []
    monkeypatch.setattr(training, "copy_rows", types.SimpleNamespace(remote=lambda *call: calls.append(call) or 0))
    return calls


def test_the_rows_stage_copies_the_base_the_commits_sft_recipe_names_into_the_runs_model_directory(
    training, monkeypatch, tmp_path
):
    calls = _rows_launch(training, monkeypatch, tmp_path / "repo", "model_name_or_path: org/committed-base\n")
    training.main("rows", "--run", "rows-1")
    ((_, run, command),) = calls
    assert run == "rows-1"
    assert command[command.index("--model_id") + 1] == "org/committed-base"
    assert command[command.index("--output_dir") + 1] == "/runs/rows-1/model"


def test_a_commit_whose_sft_recipe_names_no_plain_base_refuses_the_rows_stage_before_modal_runs_it(
    training, monkeypatch, tmp_path, capsys
):
    calls = _rows_launch(training, monkeypatch, tmp_path / "repo", 'model_name_or_path: "org/quoted-base"\n')
    with pytest.raises(SystemExit) as exited:
        training.main("rows", "--run", "rows-1")
    assert exited.value.code == 2
    assert "holds 0 top-level, unquoted model_name_or_path entries" in capsys.readouterr().err
    assert calls == []


def test_sft_with_no_init_is_refused_before_modal_runs_anything(training, monkeypatch, capsys):
    """The recipe names the Base release, whose chat tokens' rows a short SFT does not learn apart."""
    monkeypatch.setattr(training, "resolve_commit", mock.Mock(side_effect=AssertionError("resolved a commit")))
    with pytest.raises(SystemExit) as exited:
        training.main("sft", "--run", "sft-1", "--data", "collect-1")
    assert exited.value.code == 2
    assert "sft needs --init: the recipe's Base release never trained its chat tokens' rows" in capsys.readouterr().err


@pytest.mark.parametrize("outcome", [3, OSError("the container lost its disk")], ids=["exit 3", "raised"])
def test_the_rows_container_runs_the_copy_on_the_hub_cache_and_publishes_the_run_however_it_ends(
    training, monkeypatch, tmp_path, outcome
):
    events, runs_root, workspace = [], tmp_path / "runs", tmp_path / "workspace"

    def run(command, **options):
        events.append(("run", command, options))
        if isinstance(outcome, Exception):
            raise outcome
        return subprocess.CompletedProcess(command, outcome)

    volume = types.SimpleNamespace(reload=lambda: events.append("reload"), commit=lambda: events.append("commit"))
    monkeypatch.setattr(training, "WORKSPACE", workspace)
    monkeypatch.setattr(training, "unpack_snapshot", lambda snapshot, path: events.append(("unpack", snapshot, path)))
    monkeypatch.setattr(training, "run_dir", lambda name: PurePosixPath((runs_root / name).as_posix()))
    monkeypatch.setattr(training, "runs", volume)
    monkeypatch.setattr(training, "subprocess", types.SimpleNamespace(run=run))

    if isinstance(outcome, Exception):
        with pytest.raises(OSError, match="lost its disk"):
            training.copy_rows(b"snapshot", "rows-1", ["python", "copy"])
    else:
        assert training.copy_rows(b"snapshot", "rows-1", ["python", "copy"]) == outcome

    assert [event if isinstance(event, str) else event[0] for event in events] == ["unpack", "reload", "run", "commit"]
    assert events[0][1:] == (b"snapshot", workspace)
    _, command, options = events[2]
    assert (command, options["cwd"]) == (["python", "copy"], workspace)
    assert (options["env"]["HF_HOME"], options["env"]["PYTHONPATH"]) == ("/hf-cache", str(workspace))
    assert (runs_root / "rows-1").is_dir()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
