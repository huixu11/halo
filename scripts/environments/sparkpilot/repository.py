"""The repository a SparkPilot end-to-end run ships to Modal: the commit a ref names, refused when it lacks a script
the run executes, one of its files, its tree as a gzipped tar unpacked over the copy a Halo image holds, the
environment a command of it runs in, and the output directory the run's results land in, refused inside the
repository or over an earlier result."""

from __future__ import annotations

import gzip
import io
import os
import shutil
import subprocess
import tarfile
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# Where a Halo image holds the repository, installed editable, so a commit unpacked over it is the one Halo imports.
WORKSPACE = Path("/workspace")


def _git(repo: Path, *arguments: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *arguments], check=True, capture_output=True).stdout


def resolve_commit(ref: str, repo: Path = REPO_ROOT) -> str:
    """The full hash of the commit ``ref`` names in ``repo``. Raises ValueError when it names none."""
    try:
        return _git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").decode().strip()
    except subprocess.CalledProcessError:
        raise ValueError(f"--commit {ref} names no commit of {repo}") from None


def _holds_file(commit: str, path: str, repo: Path) -> bool:
    try:
        return _git(repo, "cat-file", "-t", f"{commit}:{path}").strip() == b"blob"
    except subprocess.CalledProcessError:
        return False


def reject_missing_scripts(commit: str, scripts: Iterable[str], repo: Path = REPO_ROOT) -> None:
    """Raises ValueError when ``commit`` holds no file at one of ``scripts``, the scripts a run executes, each by its
    path from the repository root."""
    if missing := [script for script in scripts if not _holds_file(commit, script, repo)]:
        raise ValueError(
            f"commit {commit} holds no {', '.join(missing)}: pass a --commit holding every script the run executes"
        )


def read_committed_file(commit: str, path: str, repo: Path = REPO_ROOT) -> bytes:
    """The file at ``path``, from the repository root, byte for byte as ``commit`` stores it. Raises ValueError when
    the commit holds no such file."""
    try:
        return _git(repo, "cat-file", "blob", f"{commit}:{path}")
    except subprocess.CalledProcessError:
        raise ValueError(
            f"commit {commit} holds no file {path}: name one by its path from the repository root"
        ) from None


def build_snapshot(commit: str, repo: Path = REPO_ROOT) -> bytes:
    """``commit``'s tree as a gzipped tar, each file byte for byte as the commit stores it, whatever line-ending
    conversion the local checkout applies."""
    return gzip.compress(_git(repo, "-c", "core.autocrlf=false", "archive", "--format=tar", commit))


def unpack_snapshot(snapshot: bytes, workspace: Path) -> None:
    """Empties ``workspace`` and unpacks the gzipped tar ``snapshot`` into it, so it holds that commit's files
    alone."""
    for entry in workspace.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    with tarfile.open(fileobj=io.BytesIO(snapshot), mode="r:gz") as archive:
        archive.extractall(workspace, filter="tar")


def build_workspace_env(workspace: Path) -> dict[str, str]:
    """This process's environment as ``docker run -e PYTHONPATH=<workspace>`` gives it, without Modal's own
    variables, for a command of the repository in ``workspace``."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("MODAL_")}
    return env | {"PYTHONPATH": str(workspace)}


def reject_output_dir(output_dir: Path, outputs: Iterable[Path]) -> None:
    """Raises ValueError when ``output_dir`` lies inside the repository, where a result could be committed with the
    code, or already holds one of ``outputs``, the files a run writes there."""
    if output_dir.resolve().is_relative_to(REPO_ROOT):
        raise ValueError(f"--output_dir {output_dir} lies inside the repository {REPO_ROOT}: name one outside it")
    if taken := [path.name for path in outputs if path.exists()]:
        raise ValueError(f"--output_dir {output_dir} already holds {', '.join(taken)}: name a new directory")
