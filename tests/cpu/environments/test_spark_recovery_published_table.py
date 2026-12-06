"""The published Spark recovery replay table: given no directory, a command reads the table folder of the dataset's
snapshot at a full commit hash, downloaded with no token and with that folder's files alone; a given directory is read
as given, with nothing downloaded; and every command and Modal runner that reads the table takes --table optionally,
still requires --split and resolves the table once, the eval command loading the table it resolves."""

import ast
import inspect
import re
from pathlib import Path

import huggingface_hub
import pytest

from scripts.environments.spark_recovery.published_table import TABLE_DATASET, TABLE_REVISION, resolve_table_dir
from tests.cpu.environments.spark_recovery_hub import patch_table_download
from tests.cpu.environments.spark_recovery_sources import SPARK_RECOVERY, declared_flags, required_flags

EVALUATE = SPARK_RECOVERY / "evaluate.py"
# The five commands that read the replay table, then the Modal runners of two of them.
TABLE_READERS = [
    EVALUATE,
    *(SPARK_RECOVERY / name for name in ("baselines.py", "training_data.py", "train.py", "prompt_overlap.py")),
    *(SPARK_RECOVERY / name for name in ("modal_evaluation.py", "modal_training.py")),
]


def _call_sources(path: Path, function: str) -> list[str]:
    """The source of each call of ``function``, by its bare name, in ``path``."""
    return [
        ast.unparse(node)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == function
    ]


def test_given_no_directory_the_table_is_the_table_folder_of_the_pinned_snapshot_downloaded_with_no_token(
    tmp_path, monkeypatch
):
    """The arguments also bind to the installed huggingface_hub's snapshot_download, the lock's in the Halo image."""
    download = patch_table_download(monkeypatch, tmp_path / "snapshot")
    assert resolve_table_dir(None) == tmp_path / "snapshot" / "table"
    expected = {"repo_type": "dataset", "revision": TABLE_REVISION, "allow_patterns": ["table/*"], "token": False}
    assert download.calls == [((TABLE_DATASET,), expected)]
    inspect.signature(huggingface_hub.snapshot_download).bind(TABLE_DATASET, **expected)


def test_a_given_directory_is_read_as_given_and_nothing_is_downloaded(tmp_path, monkeypatch):
    download = patch_table_download(monkeypatch, tmp_path / "snapshot")
    assert resolve_table_dir(tmp_path / "table") == tmp_path / "table"
    assert resolve_table_dir(Path("relative") / "table") == Path("relative") / "table"
    assert download.calls == []


def test_the_revision_is_a_full_commit_hash():
    """A branch or a tag could move the table under results already scored on it."""
    assert re.fullmatch("[0-9a-f]{40}", TABLE_REVISION)


@pytest.mark.parametrize("path", TABLE_READERS, ids=lambda path: path.name)
def test_each_command_and_runner_takes_the_table_optionally_and_resolves_it_once(path):
    assert "--table" in declared_flags(path) and "--table" not in required_flags(path)
    assert "--split" in required_flags(path)
    assert _call_sources(path, "resolve_table_dir") == ["resolve_table_dir(options.table)"]


def test_the_eval_command_loads_the_table_it_resolves():
    """Read from its source, since the command imports an OpenAI client and Halo, which a test host may lack; the
    other commands run with the table omitted in their own tests."""
    assert _call_sources(EVALUATE, "load_replay_table") == ["load_replay_table(resolve_table_dir(options.table))"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
