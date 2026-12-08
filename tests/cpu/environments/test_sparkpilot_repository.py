#!/usr/bin/env python
"""The repository as the SparkPilot Modal launcher ships it: a ref resolved to its commit or refused, a commit refused
when it lacks a script the run executes, the launcher's directory refused where the working tree differs from the
commit, a file read as the commit stores it, the commit's snapshot holding its files, modes and links as committed
whatever attributes the repository sets, unpacked over a workspace it leaves holding that commit alone, the
environment a command of it runs in, and the output directory refused inside the repository, on a file or over an
earlier result."""

import io
import os
import re
import stat
import subprocess
import tarfile
from datetime import UTC, datetime
from pathlib import PurePosixPath

import pytest

from scripts.environments.sparkpilot.repository import (
    REPO_ROOT,
    build_snapshot,
    build_workspace_env,
    read_committed_file,
    reject_changed_files,
    reject_missing_scripts,
    reject_output_dir,
    resolve_commit,
    unpack_snapshot,
)

SCRIPT = b"#!/bin/sh\necho ok\n"
MODULE = b"VALUE = 1\n"
# A commit's author and committer times, apart so a snapshot stamped with the author's is told from one stamped right.
AUTHORED = datetime(2001, 2, 3, 4, 5, 6, tzinfo=UTC)
COMMITTED = datetime(2002, 3, 4, 5, 6, 7, tzinfo=UTC)


def _git(repo, *arguments: str, stdin: bytes | None = None) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")
    completed = subprocess.run(
        ["git", "-C", str(repo), *identity, *arguments], input=stdin, check=True, capture_output=True
    )
    return completed.stdout.decode().strip()


def _members(snapshot: bytes) -> dict[str, tuple[tarfile.TarInfo, bytes | None]]:
    """Each member of the gzipped tar ``snapshot`` by name, with its bytes when it is a file."""
    with tarfile.open(fileobj=io.BytesIO(snapshot), mode="r:gz") as archive:
        return {
            member.name: (member, archive.extractfile(member).read() if member.isfile() else None)
            for member in archive.getmembers()
        }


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


def test_a_commit_is_refused_naming_each_script_it_lacks_whatever_the_checkout_holds(repo):
    first = resolve_commit("HEAD", repo)
    (repo / "new.sh").write_bytes(SCRIPT)
    _git(repo, "add", "new.sh")
    _git(repo, "commit", "-q", "-m", "two")
    (repo / "run.sh").unlink()
    reject_missing_scripts(resolve_commit("HEAD", repo), ["run.sh", "new.sh", "pkg/module.py"], repo)
    reject_missing_scripts(first, ["run.sh", "pkg/module.py"], repo)
    refusal = f"commit {first} holds no new.sh, pkg: pass a --commit holding every script the run executes"
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        reject_missing_scripts(first, ["run.sh", "new.sh", "pkg/module.py", "pkg"], repo)


def _modify(repo):
    (repo / "pkg" / "module.py").write_bytes(b"VALUE = 2\n")


def _delete(repo):
    (repo / "pkg" / "module.py").unlink()


def _stage_a_new_file(repo):
    (repo / "pkg" / "rows.json").write_bytes(b"[]\n")
    _git(repo, "add", "pkg/rows.json")


def _add_an_untracked_module(repo):
    (repo / "pkg" / "extra.py").write_bytes(MODULE)


def _add_a_module_gitignore_hides(repo):
    """Modal ships it all the same."""
    (repo / ".gitignore").write_bytes(b"pkg/hidden.py\n")
    (repo / "pkg" / "hidden.py").write_bytes(MODULE)


@pytest.mark.parametrize(
    ("change", "path"),
    [
        (_modify, "pkg/module.py"),
        (_delete, "pkg/module.py"),
        (_stage_a_new_file, "pkg/rows.json"),
        (_add_an_untracked_module, "pkg/extra.py"),
        (_add_a_module_gitignore_hides, "pkg/hidden.py"),
    ],
)
def test_the_launchers_directory_is_refused_where_the_working_tree_differs_from_the_commit(repo, change, path):
    head = resolve_commit("HEAD", repo)
    # Not differences: the checkout's own line endings, an untracked file Modal does not ship, a change elsewhere.
    (repo / "pkg" / "module.py").write_bytes(MODULE.replace(b"\n", b"\r\n"))
    (repo / "pkg" / "notes.txt").write_bytes(b"notes\n")
    (repo / "run.sh").write_bytes(b"changed\n")
    reject_changed_files(head, PurePosixPath("pkg"), repo)
    change(repo)
    refusal = f"the working tree's pkg/ differs from commit {head} at {path}: the launcher runs from the working tree"
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}"):
        reject_changed_files(head, PurePosixPath("pkg"), repo)


def test_the_launchers_directory_is_refused_against_a_commit_whose_copy_differs_from_the_checkouts(repo):
    first = resolve_commit("HEAD", repo)
    _modify(repo)
    _git(repo, "commit", "-q", "-am", "two")
    reject_changed_files(resolve_commit("HEAD", repo), PurePosixPath("pkg"), repo)
    with pytest.raises(ValueError, match=f"differs from commit {first} at pkg/module.py: "):
        reject_changed_files(first, PurePosixPath("pkg"), repo)


def test_a_comparison_git_cannot_make_is_refused_with_gits_own_error(repo):
    missing = "0" * 40
    refusal = f"git cannot compare the working tree's pkg/ with commit {missing}: fatal: "
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}"):
        reject_changed_files(missing, PurePosixPath("pkg"), repo)


def test_the_snapshot_holds_each_file_as_committed_whatever_attributes_the_repository_sets(repo):
    """Attributes in the commit's tree and in the repository's info/attributes, over a checkout that turns LF into
    CRLF: applied, export-ignore would drop a file and eol=crlf rewrite the others."""
    (repo / ".gitattributes").write_bytes(b"module.py export-ignore\n*.sh text eol=crlf\n")
    _git(repo, "add", ".gitattributes")
    _git(repo, "commit", "-q", "-m", "attributes")
    (repo / ".git" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "info" / "attributes").write_bytes(b"* text eol=crlf\n")
    head = resolve_commit("HEAD", repo)
    paths = _git(repo, "ls-tree", "-r", "--name-only", head).splitlines()
    assert sorted(paths) == [".gitattributes", "pkg/module.py", "run.sh"]
    snapshot = {name: content for name, (_, content) in _members(build_snapshot(head, repo)).items()}
    assert snapshot == {path: read_committed_file(head, path, repo) for path in paths}


def _commit_modes(repo):
    """A commit adding an executable script, a symlink to the module and a submodule."""
    (repo / "tool.sh").write_bytes(SCRIPT)
    _git(repo, "add", "tool.sh")
    _git(repo, "update-index", "--chmod=+x", "tool.sh")
    target = _git(repo, "hash-object", "-w", "--stdin", stdin=b"pkg/module.py")
    _git(repo, "update-index", "--add", "--cacheinfo", f"120000,{target},link")
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{resolve_commit('HEAD', repo)},vendor/lib")
    _git(repo, "commit", "-q", "-m", "modes")


def test_the_snapshot_keeps_modes_and_links_takes_the_committer_time_and_leaves_out_submodules(repo, monkeypatch):
    monkeypatch.setenv("GIT_AUTHOR_DATE", AUTHORED.isoformat())
    monkeypatch.setenv("GIT_COMMITTER_DATE", COMMITTED.isoformat())
    _commit_modes(repo)
    snapshot = build_snapshot(resolve_commit("HEAD", repo), repo)
    members = {name: member for name, (member, _) in _members(snapshot).items()}
    assert sorted(members) == ["link", "pkg/module.py", "run.sh", "tool.sh"]
    modes = {name: member.mode for name, member in members.items() if member.isfile()}
    assert modes == {"pkg/module.py": 0o644, "run.sh": 0o644, "tool.sh": 0o755}
    assert members["link"].issym() and members["link"].linkname == "pkg/module.py"
    assert {member.mtime for member in members.values()} == {int(COMMITTED.timestamp())}


def _commit_odd_file(repo, sha):
    """A commit whose tree holds ``odd.txt`` as the blob ``sha``, whatever object git stores under it, if any."""
    _git(repo, "read-tree", "HEAD")
    _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{sha},odd.txt")
    return _git(repo, "commit-tree", _git(repo, "write-tree", "--missing-ok"), "-p", "HEAD", "-m", "odd")


def test_a_file_whose_blob_git_answers_with_another_object_or_none_is_refused(repo):
    missing, tree = "1" * 40, _git(repo, "rev-parse", "HEAD^{tree}")
    for sha, answer in ((missing, "missing"), (tree, f"tree {_git(repo, 'cat-file', '-s', tree)}")):
        commit = _commit_odd_file(repo, sha)
        refusal = f"git cat-file answered '{sha} {answer}' for the blob {sha} at odd.txt of commit {commit}: "
        with pytest.raises(ValueError, match=f"^{re.escape(refusal)}"):
            build_snapshot(commit, repo)


def test_a_snapshot_of_a_commit_git_cannot_read_is_refused(repo):
    with pytest.raises(ValueError, match=f"^git cannot read commit {'0' * 40}: fatal: "):
        build_snapshot("0" * 40, repo)


def test_a_file_reads_as_the_commit_stores_it_and_a_path_it_holds_no_file_at_is_refused(repo):
    head = resolve_commit("HEAD", repo)
    (repo / "pkg" / "module.py").write_bytes(b"VALUE = 2\r\n")
    assert read_committed_file(head, "pkg/module.py", repo) == MODULE
    assert read_committed_file(head, "run.sh", repo) == SCRIPT
    for path in ("pkg/missing.py", "pkg"):
        with pytest.raises(ValueError, match=f"commit {head} holds no file {path}: name one by its path"):
            read_committed_file(head, path, repo)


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


@pytest.mark.skipif(os.name == "nt", reason="Windows holds no executable bit; the image runs this test")
def test_the_unpacked_snapshot_keeps_the_executable_bit_and_the_symlink(repo, tmp_path):
    _commit_modes(repo)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    unpack_snapshot(build_snapshot(resolve_commit("HEAD", repo), repo), workspace)
    modes = {name: stat.S_IMODE((workspace / name).stat().st_mode) for name in ("tool.sh", "run.sh")}
    assert modes == {"tool.sh": 0o755, "run.sh": 0o644}
    assert (workspace / "link").is_symlink() and os.readlink(workspace / "link") == "pkg/module.py"
    assert (workspace / "link").read_bytes() == MODULE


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
    for inside in (REPO_ROOT, REPO_ROOT / "sparkpilot-runs", REPO_ROOT / "scripts" / ".." / "sparkpilot-runs"):
        with pytest.raises(ValueError, match="lies inside the repository"):
            reject_output_dir(inside, [inside / "report.json"])
    reject_output_dir(tmp_path / "new", [tmp_path / "new" / "report.json"])
    reject_output_dir(REPO_ROOT.parent / f"{REPO_ROOT.name}-runs", [])
    (tmp_path / "taken").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="names a file: name a directory"):
        reject_output_dir(tmp_path / "taken", [tmp_path / "taken" / "report.json"])
    outputs = [tmp_path / "trajectories.jsonl", tmp_path / "report.json", tmp_path / "run.json"]
    reject_output_dir(tmp_path, outputs)
    outputs[1].write_text("", encoding="utf-8")
    outputs[2].write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="already holds report.json, run.json: name a new directory"):
        reject_output_dir(tmp_path, outputs)
    reject_output_dir(tmp_path, outputs[:1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
