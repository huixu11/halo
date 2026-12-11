"""The repository a SparkPilot end-to-end run ships to Modal: the commit a ref names, refused when it lacks a script
the run executes or differs from the working tree's launcher, one of its files, its files as a gzipped tar of their
blobs unpacked over the copy a Halo image holds, the environment a command of it runs in, and the output directory the
run's results land in, refused inside the repository, on a file or over an earlier result."""

from __future__ import annotations

import gzip
import io
import os
import shutil
import subprocess
import tarfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[3]
# Where a Halo image holds the repository, installed editable, so a commit unpacked over it is the one Halo imports.
WORKSPACE = Path("/workspace")


def _git(repo: Path, *arguments: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *arguments], input=stdin, check=True, capture_output=True).stdout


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


def reject_changed_files(commit: str, directory: PurePosixPath, repo: Path = REPO_ROOT) -> None:
    """Raises ValueError when the working tree's ``directory``, by its path from the repository root, differs from
    ``commit``'s as git reports the difference: a file the commit tracks there changed, added or removed, or an
    untracked ``.py`` file, ignored or not, which Modal ships with the package. A file marked ``--assume-unchanged`` or
    ``--skip-worktree`` is not seen. Raises ValueError with git's own error when git cannot compare them."""
    try:
        changed = _git(repo, "diff", "--name-only", "-z", commit, "--", directory.as_posix()).decode().split("\0")
        untracked = _git(repo, "ls-files", "--others", "-z", "--", directory.as_posix()).decode().split("\0")
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode(errors="replace").strip()
        raise ValueError(
            f"git cannot compare the working tree's {directory}/ with commit {commit}: {detail}"
        ) from None
    if differing := sorted({path for path in changed if path} | {path for path in untracked if path.endswith(".py")}):
        raise ValueError(
            f"the working tree's {directory}/ differs from commit {commit} at {', '.join(differing)}: the launcher "
            f"runs from the working tree, locally and in the container Modal ships it to, so the run would execute "
            f"code the commit does not hold; commit the change, or check out the commit --commit names"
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
    """``commit``'s files as a gzipped tar, each byte for byte as the commit stores it: read as blobs, so no git
    attribute or line-ending setting applies. An executable keeps its bit and a symlink its target, every member takes
    the commit's committer time, and a submodule is left out. Raises ValueError when git cannot read the commit or
    answers with an object other than the blob asked for."""
    files = []
    try:
        for entry in filter(None, _git(repo, "ls-tree", "-r", "-z", commit).split(b"\0")):
            fields, _, path = entry.partition(b"\t")
            mode, kind, sha = fields.split(b" ")
            # A submodule's entry names a commit of another repository.
            if kind != b"commit":
                files.append((mode, sha, path.decode()))
        commit_header = _git(repo, "cat-file", "commit", commit).partition(b"\n\n")[0]
        batch = _git(repo, "cat-file", "--batch", "--buffer", stdin=b"".join(sha + b"\n" for _, sha, _ in files))
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode(errors="replace").strip()
        raise ValueError(f"git cannot read commit {commit}: {detail}") from None
    (committer,) = [line for line in commit_header.split(b"\n") if line.startswith(b"committer ")]
    committed = int(committer.rsplit(b" ", 2)[1])
    tar_file = io.BytesIO()
    position = 0
    with tarfile.open(fileobj=tar_file, mode="w") as tar:
        for mode, sha, path in files:
            # Each object comes back as "<sha> <type> <size>\n<content>\n", in the order asked for.
            end = batch.index(b"\n", position)
            header = batch[position:end]
            if header.split(b" ")[:2] != [sha, b"blob"]:
                raise ValueError(
                    f"git cat-file answered {header.decode(errors='replace')!r} for the blob {sha.decode()} at {path} "
                    f"of commit {commit}: the repository lacks that blob or stores another object under its id; check "
                    f"it with git fsck"
                )
            size = int(header.rsplit(b" ", 1)[1])
            content = batch[end + 1 : end + 1 + size]
            position = end + 1 + size + 1
            member = tarfile.TarInfo(path)
            member.mtime = committed
            if mode == b"120000":
                member.type = tarfile.SYMTYPE
                member.linkname = content.decode()
                tar.addfile(member)
            else:
                member.mode = 0o755 if mode == b"100755" else 0o644
                member.size = size
                tar.addfile(member, io.BytesIO(content))
    return gzip.compress(tar_file.getvalue())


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
    code, names a file, or already holds one of ``outputs``, the files a run writes there."""
    if output_dir.resolve().is_relative_to(REPO_ROOT):
        raise ValueError(f"--output_dir {output_dir} lies inside the repository {REPO_ROOT}: name one outside it")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"--output_dir {output_dir} names a file: name a directory")
    if taken := [path.name for path in outputs if path.exists()]:
        raise ValueError(f"--output_dir {output_dir} already holds {', '.join(taken)}: name a new directory")
