#!/usr/bin/env python
"""``resolve_checkpoint_source`` reads the Hub cache alone offline, since a fetching call lists a pinned commit through
the Hub and raises. Online it still fetches, without the vendor weight dumps no tool reads. Given the keys a tool
reads, it fetches the index and then only the weight files holding them, at the index's commit, and refuses a cache
that lacks one, naming the index when it holds neither the index nor a single weight file."""

import json
import re
from pathlib import Path

import pytest
from huggingface_hub import constants as hub_constants
from huggingface_hub.utils import filter_repo_objects

from halo.checkpoint.format import SAFETENSORS_INDEX_FILE, SAFETENSORS_WEIGHTS_FILE
from halo.checkpoint.tools import offline_export
from halo.checkpoint.tools.offline_export import resolve_checkpoint_source

REPO = "org/model"
COMMIT = "c" * 40
HEAD_SHARD = "model-00002-of-00002.safetensors"
# A sharded repo whose head sits in a shard of its own, beside a config and a vendor dump.
SHARDED_REPO = {
    SAFETENSORS_INDEX_FILE: json.dumps(
        {
            "metadata": {},
            "weight_map": {"model.layers.0.weight": "model-00001-of-00002.safetensors", "lm_head.weight": HEAD_SHARD},
        }
    ),
    "model-00001-of-00002.safetensors": "trunk",
    HEAD_SHARD: "head",
    "config.json": "{}",
    "original/model.safetensors": "dump",
}


def _stage_snapshot(cache: Path, files: dict[str, str]) -> Path:
    """``files`` as the cached snapshot of :data:`REPO` at :data:`COMMIT`, its default branch, with its ref and no tree
    listing."""
    storage = cache / f"models--{REPO.replace('/', '--')}"
    (storage / "refs").mkdir(parents=True)
    (storage / "refs" / "main").write_text(COMMIT)
    snapshot = storage / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    for name, text in files.items():
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / name).write_text(text)
    assert not (storage / "trees").exists()
    return snapshot


@pytest.mark.parametrize("revision", [COMMIT, None], ids=["pinned", "main"])
def test_offline_a_cached_snapshot_resolves_without_its_tree_listing(tmp_path, monkeypatch, revision):
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    snapshot = _stage_snapshot(
        tmp_path / "hub", {"config.json": json.dumps({"model_type": "llama"}), SAFETENSORS_WEIGHTS_FILE: ""}
    )
    assert resolve_checkpoint_source(REPO, revision) == str(snapshot)


def test_online_the_resolver_may_fetch(monkeypatch):
    calls = []
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(offline_export, "snapshot_download", lambda repo, **kwargs: calls.append(kwargs) or "dir")
    assert resolve_checkpoint_source(REPO, COMMIT) == "dir"
    assert [(call["revision"], call.get("local_files_only", False)) for call in calls] == [(COMMIT, False)]


def test_a_hub_fetch_leaves_the_vendor_weight_dumps_behind(monkeypatch):
    """Fetching gpt-oss's ``original/`` and ``metal/`` downloads the model three times over for nothing."""
    calls = []
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(offline_export, "snapshot_download", lambda repo, **kwargs: calls.append(kwargs) or "dir")
    resolve_checkpoint_source(REPO, COMMIT)

    top_level = ["config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors"]
    # Exact directory names: an adapter's carried config shares the dump's prefix and is kept.
    kept_subfolder = ["original_adapter_config/adapter_config.json"]
    dumps = ["original/model.safetensors", "original/config.json", "metal/model.bin"]
    listing = [*top_level, *kept_subfolder, *dumps]
    assert list(filter_repo_objects(listing, ignore_patterns=calls[0].get("ignore_patterns"))) == [
        *top_level,
        *kept_subfolder,
    ]


def test_offline_a_keyed_resolve_needs_only_the_index_and_the_shards_holding_the_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    snapshot = _stage_snapshot(
        tmp_path / "hub", {name: SHARDED_REPO[name] for name in (SAFETENSORS_INDEX_FILE, HEAD_SHARD)}
    )
    assert resolve_checkpoint_source(REPO, keys=["lm_head.weight"]) == str(snapshot)


def test_offline_a_keyed_resolve_refuses_a_cache_without_a_shard_holding_a_key(tmp_path, monkeypatch):
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    _stage_snapshot(tmp_path / "hub", {name: text for name, text in SHARDED_REPO.items() if name != HEAD_SHARD})
    with pytest.raises(
        FileNotFoundError, match=re.escape(f"lacks {HEAD_SHARD}, which hold the tensors the tool reads")
    ):
        resolve_checkpoint_source(REPO, keys=["lm_head.weight"])


def test_offline_a_keyed_resolve_of_a_cache_holding_no_weight_file_names_the_index(tmp_path, monkeypatch):
    """A tool that loads the tokenizer first leaves a snapshot holding its files and no weight file at all."""
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    _stage_snapshot(tmp_path / "hub", {"config.json": "{}", "tokenizer.json": "{}"})
    with pytest.raises(
        FileNotFoundError, match=re.escape(f"holds no {SAFETENSORS_INDEX_FILE}, which names the shards")
    ):
        resolve_checkpoint_source(REPO, keys=["lm_head.weight"])


def _remote(files: dict[str, str], cache: Path, calls: list[dict]):
    """``snapshot_download`` over a repo holding ``files`` at :data:`COMMIT`, into ``cache``, recording each call."""

    def download(repo_id, *, revision=None, local_files_only=False, allow_patterns=None, ignore_patterns=None):
        calls.append({"revision": revision, "allow_patterns": allow_patterns, "ignore_patterns": ignore_patterns})
        snapshot = cache / COMMIT
        for name in filter_repo_objects(sorted(files), allow_patterns=allow_patterns, ignore_patterns=ignore_patterns):
            (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / name).write_text(files[name])
        return str(snapshot)

    return download


@pytest.mark.parametrize(
    ("files", "fetched"),
    [
        (SHARDED_REPO, [HEAD_SHARD, SAFETENSORS_INDEX_FILE]),
        ({SAFETENSORS_WEIGHTS_FILE: "whole", "config.json": "{}"}, [SAFETENSORS_WEIGHTS_FILE]),
    ],
    ids=["sharded", "single file"],
)
def test_online_a_keyed_fetch_takes_the_index_then_the_shards_holding_the_keys_at_its_commit(
    tmp_path, monkeypatch, files, fetched
):
    calls = []
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(offline_export, "snapshot_download", _remote(files, tmp_path / "hub", calls))

    snapshot = Path(resolve_checkpoint_source(REPO, "main", keys=["lm_head.weight"]))

    assert sorted(path.relative_to(snapshot).as_posix() for path in snapshot.rglob("*") if path.is_file()) == fetched
    assert [call["revision"] for call in calls] == ["main", COMMIT], "the shards were not read at the index's commit"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
