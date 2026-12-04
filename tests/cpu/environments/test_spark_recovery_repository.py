"""The repository as the Spark recovery Modal runners ship it: a ref resolved to its commit or refused, the commit's
snapshot holding each file as committed whatever the checkout's line-ending conversion, unpacked over a workspace it
leaves holding that commit alone, the environment a command of it runs in, and the output directory refused inside
the repository or over an earlier result."""

import subprocess

import pytest

from scripts.environments.spark_recovery.repository import (
    REPO_ROOT,
    build_snapshot,
    build_workspace_env,
    reject_output_dir,
    resolve_commit,
    unpack_snapshot,
)

SCRIPT = b"#!/bin/sh\necho ok\n"
MODULE = b"VALUE = 1\n"


def _git(repo, *arguments: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")
    completed = subprocess.run(["git", "-C", str(repo), *identity, *arguments], check=True, capture_output=True)
    return completed.stdout.decode().strip()


@pytest.fixture
def repo(tmp_path):
    """A repository of one commit, holding a script and a module, whose checkout turns LF into CRLF."""
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "core.autocrlf", "true")
    (path / "run.sh").write_bytes(SCRIPT)
    (path / "pkg").mkdir()
    (path / "pkg" / "module.py").write_bytes(MODULE)
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "one")
    _git(path, "tag", "one")
    return path


def test_a_ref_resolves_to_the_full_hash_of_its_commit_and_a_ref_naming_none_is_refused(repo):
    head = _git(repo, "rev-parse", "HEAD")
    assert len(head) == 40
    assert resolve_commit("HEAD", repo) == head
    assert resolve_commit("one", repo) == head
    assert resolve_commit(head[:10], repo) == head
    for ref in ("no-such-branch", "HEAD~1", f"{head}:run.sh"):
        with pytest.raises(ValueError, match=f"--commit {ref} names no commit of"):
            resolve_commit(ref, repo)


def test_the_snapshot_unpacks_the_commit_as_committed_over_a_workspace_it_empties(repo, tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "halo" / "models").mkdir(parents=True)
    (workspace / "halo" / "models" / "stale.py").write_text("stale", encoding="utf-8")
    (workspace / ".hidden").write_text("stale", encoding="utf-8")
    (workspace / "run.sh").write_bytes(b"stale")
    unpack_snapshot(build_snapshot(resolve_commit("HEAD", repo), repo), workspace)
    files = {path.relative_to(workspace).as_posix() for path in workspace.rglob("*") if path.is_file()}
    assert files == {"run.sh", "pkg/module.py"}
    assert sorted(path.name for path in workspace.iterdir()) == ["pkg", "run.sh"]
    assert (workspace / "run.sh").read_bytes() == SCRIPT, "the checkout's CRLF conversion reached the snapshot"
    assert (workspace / "pkg" / "module.py").read_bytes() == MODULE


def test_a_command_of_the_commit_runs_in_the_containers_environment_without_modals_own(monkeypatch, tmp_path):
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")
    monkeypatch.setenv("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    monkeypatch.setenv("HF_HOME", "/hf")
    monkeypatch.setenv("PYTHONPATH", "/root")
    env = build_workspace_env(tmp_path)
    assert not [name for name in env if name.startswith("MODAL_")]
    assert env["PYTHONPATH"] == str(tmp_path)
    assert env["HF_HOME"] == "/hf"


def test_the_output_directory_lies_outside_the_repository_and_holds_none_of_the_runs_outputs(tmp_path):
    for inside in (REPO_ROOT, REPO_ROOT / "eval-results", REPO_ROOT / "scripts" / ".." / "eval-results"):
        with pytest.raises(ValueError, match="lies inside the repository"):
            reject_output_dir(inside, [inside / "summary.json"])
    reject_output_dir(tmp_path / "new", [tmp_path / "new" / "summary.json"])
    reject_output_dir(REPO_ROOT.parent / f"{REPO_ROOT.name}-results", [])
    outputs = [tmp_path / "train.log", tmp_path / "summary.json"]
    reject_output_dir(tmp_path, outputs)
    outputs[1].write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="already holds summary.json"):
        reject_output_dir(tmp_path, outputs)
    reject_output_dir(tmp_path, outputs[:1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
