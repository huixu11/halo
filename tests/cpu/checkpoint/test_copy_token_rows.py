#!/usr/bin/env python
"""``copy_token_rows`` writes a copy of a base checkpoint whose rows of the named tokens, in every vocabulary-indexed
weight, are the donor's. Every other row, tensor and file is the base's, a shard holding no such weight is linked
unread, a Hub donor's weights are fetched by the keys of those weights alone, each revision pins its checkpoint's
tokenizer and weights alike, and a rewrite that reads back otherwise publishes nothing. Refused before anything is
written: a token that is not one id, the same in both tokenizers, or one past the config's vocab_size; a base with no
floating-point tensor of vocab_size rows; a donor saved as per-rank EP shards, or whose weight is missing or of another
shape or dtype."""

import json
import os
import re
from unittest.mock import Mock

import pytest
import torch
from huggingface_hub import constants as hub_constants
from safetensors.torch import load_file, save_file

from halo.checkpoint.format import (
    SAFETENSORS_INDEX_FILE,
    SAFETENSORS_METADATA,
    SAFETENSORS_WEIGHTS_FILE,
    ep_sharded_index_metadata,
)
from halo.checkpoint.reading import checkpoint_shard_files
from halo.checkpoint.tools import token_rows
from halo.checkpoint.tools.token_rows import copy_token_rows
from tests.common.checkpoint_io import weight_files
from tests.common.file_links import move_into_hub_blobs
from tests.common.tiny_models import word_level_tokenizer

TOKENS = ("<|im_end|>", "<tool_call>", "</tool_call>")
# Past the tokenizer's seven ids, as a release pads its embedding.
VOCAB_SIZE, HIDDEN_SIZE = 12, 8
VOCAB_WEIGHTS = ("lm_head.weight", "model.embed_tokens.weight")
# Each vocabulary-indexed weight in a shard of its own, one beside a tensor that is not one, and a shard holding none:
# only a weight indexed by vocabulary on its second dimension, and an integer table with a row per token.
SHARDS = {
    "model-00001-of-00003.safetensors": ("model.embed_tokens.weight", "model.norm.weight"),
    "model-00002-of-00003.safetensors": ("model.layers.0.proj.weight", "model.token_types"),
    "model-00003-of-00003.safetensors": ("lm_head.weight",),
}
UNTOUCHED = "model-00002-of-00003.safetensors"
REPO = "org/donor"
COMMIT = "d" * 40


def _tensors(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator).to(torch.bfloat16)

    return {
        "model.embed_tokens.weight": draw(VOCAB_SIZE, HIDDEN_SIZE),
        "model.norm.weight": draw(HIDDEN_SIZE),
        "model.layers.0.proj.weight": draw(HIDDEN_SIZE, VOCAB_SIZE),
        "model.token_types": torch.arange(VOCAB_SIZE) * (seed + 1),
        "lm_head.weight": draw(VOCAB_SIZE, HIDDEN_SIZE),
    }


def _tokenizer(specials=TOKENS):
    """``specials`` added whole, numbered after the four ids of the words in the order given."""
    tokenizer = word_level_tokenizer(("hello", "world"))
    tokenizer.add_tokens(list(specials), special_tokens=True)
    return tokenizer


def _token_ids() -> list[int]:
    return _tokenizer().convert_tokens_to_ids(list(TOKENS))


def _write_checkpoint(path, tensors, *, shards=SHARDS, tokenizer=None, config=None):
    """``tensors`` in ``shards``, indexed when there is more than one, beside a config and a tokenizer."""
    path.mkdir(parents=True)
    for shard, keys in shards.items():
        save_file({key: tensors[key] for key in keys}, str(path / shard), metadata=SAFETENSORS_METADATA)
    if len(shards) > 1:
        weight_map = {key: shard for shard, keys in shards.items() for key in keys}
        (path / SAFETENSORS_INDEX_FILE).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (path / "config.json").write_text(json.dumps(config or {"model_type": "qwen3", "vocab_size": VOCAB_SIZE}))
    (tokenizer or _tokenizer()).save_pretrained(str(path))
    return path


def _single_file_donor(path, tensors=None, **kwargs):
    tensors = tensors or _tensors(1)
    return _write_checkpoint(path, tensors, shards={SAFETENSORS_WEIGHTS_FILE: tuple(tensors)}, **kwargs)


def _hub_donor(tmp_path, monkeypatch, tensors):
    """``tensors`` as the cached snapshot of :data:`REPO` at :data:`COMMIT`, its default branch, read offline."""
    storage = tmp_path / "hub" / f"models--{REPO.replace('/', '--')}"
    (storage / "refs").mkdir(parents=True)
    (storage / "refs" / "main").write_text(COMMIT)
    monkeypatch.setattr(hub_constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return _write_checkpoint(storage / "snapshots" / COMMIT, tensors)


def _read(directory) -> dict[str, torch.Tensor]:
    return {
        key: tensor for shard in checkpoint_shard_files(str(directory)) for key, tensor in load_file(shard).items()
    }


@pytest.fixture
def base(tmp_path):
    return _write_checkpoint(tmp_path / "base", _tensors(0))


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "qwen3", "vocab_size": VOCAB_SIZE},
        # A top-level vocab_size no tensor matches: a composite's text config holds its embedding's row count.
        {"model_type": "qwen3", "vocab_size": 7, "text_config": {"vocab_size": VOCAB_SIZE}},
    ],
    ids=["flat", "composite"],
)
def test_the_copy_holds_the_donors_rows_of_the_tokens_and_the_base_everywhere_else(tmp_path, monkeypatch, config):
    base, out = _write_checkpoint(tmp_path / "base", _tensors(0), config=config), tmp_path / "out"
    donor = _single_file_donor(tmp_path / "donor")
    loaded = Mock(wraps=token_rows.load_file)
    monkeypatch.setattr(token_rows, "load_file", loaded)

    assert copy_token_rows(str(base), str(donor), TOKENS, str(out)) == list(VOCAB_WEIGHTS)

    ids = _token_ids()
    others = [row for row in range(VOCAB_SIZE) if row not in ids]
    before, given, after = _read(base), _read(donor), _read(out)
    assert set(after) == set(before)
    for key in VOCAB_WEIGHTS:
        assert not torch.equal(before[key][ids], given[key][ids]), "premise: the donor's rows differ from the base's"
        assert torch.equal(after[key][ids], given[key][ids]), f"{key} does not hold the donor's rows of the tokens"
        assert torch.equal(after[key][others], before[key][others]), f"{key} changed the rows of other tokens"
    for key in set(before) - set(VOCAB_WEIGHTS):
        assert torch.equal(after[key], before[key]), f"{key} is not indexed by token id and changed"
    read = sorted(os.path.basename(call.args[0]) for call in loaded.call_args_list)
    assert read == sorted(set(SHARDS) - {UNTOUCHED}), read
    assert (out / UNTOUCHED).read_bytes() == (base / UNTOUCHED).read_bytes()
    assert weight_files(str(out), include_index=True) == weight_files(str(base), include_index=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", SAFETENSORS_INDEX_FILE):
        assert (out / name).read_bytes() == (base / name).read_bytes(), f"{name} is not the base's"
    assert not [name for name in os.listdir(out) if name.startswith(".")], "a staged shard was left behind"


def test_a_hub_donor_is_fetched_by_the_keys_of_the_vocabulary_weights_alone(tmp_path, base, monkeypatch):
    # Offline the cache answers whatever a fetch allows, so the keys the tool asks for are what pins the fetch.
    (_hub_donor(tmp_path, monkeypatch, _tensors(1)) / UNTOUCHED).unlink()
    resolved, out = Mock(wraps=token_rows.resolve_checkpoint_source), tmp_path / "out"
    monkeypatch.setattr(token_rows, "resolve_checkpoint_source", resolved)

    assert copy_token_rows(str(base), REPO, TOKENS, str(out)) == list(VOCAB_WEIGHTS)

    asked = {call.args[0]: sorted(call.kwargs.get("keys", ())) or None for call in resolved.call_args_list}
    assert asked == {str(base): None, REPO: list(VOCAB_WEIGHTS)}, "the donor was not fetched by its weights' keys"
    ids, given, after = _token_ids(), _tensors(1), _read(out)
    for key in VOCAB_WEIGHTS:
        assert torch.equal(after[key][ids], given[key][ids]), f"{key} does not hold the cached donor's rows"


def test_a_base_in_a_hub_cache_snapshot_is_written_as_files(tmp_path):
    """A snapshot holds each file as a relative symlink into the cache's ``blobs/``, which dangles from the output, so
    the shard holding no vocabulary weight must be linked to its blob rather than carried as the symlink."""
    base = _write_checkpoint(tmp_path / "models--org--base" / "snapshots" / COMMIT, _tensors(0))
    blobs = {path.name: move_into_hub_blobs(path) for path in sorted(base.iterdir()) if path.is_file()}
    donor, out = _single_file_donor(tmp_path / "donor"), tmp_path / "out"

    copy_token_rows(str(base), str(donor), TOKENS, str(out))

    carried = sorted(name for name in os.listdir(out) if (out / name).is_symlink())
    assert not carried, f"{carried} carry the snapshot's relative symlinks, which dangle from {out}"
    for shard, keys in SHARDS.items():
        assert sorted(load_file(str(out / shard))) == sorted(keys), f"{shard} does not read as the base's shard"
    assert os.path.samefile(out / UNTOUCHED, blobs[UNTOUCHED]), f"{UNTOUCHED} was copied, not linked to its blob"


def test_each_revision_pins_its_checkpoints_tokenizer_and_weights_alike(tmp_path, base, monkeypatch):
    """A tokenizer read at the default branch beside weights read at a pinned commit would go unnoticed."""
    donor, out = _single_file_donor(tmp_path / "donor"), tmp_path / "out"
    tokenizers = Mock(wraps=token_rows.load_processing_class)
    weights = Mock(wraps=token_rows.resolve_checkpoint_source)
    monkeypatch.setattr(token_rows, "load_processing_class", tokenizers)
    monkeypatch.setattr(token_rows, "resolve_checkpoint_source", weights)

    copy_token_rows(str(base), str(donor), TOKENS, str(out), revision="base-rev", donor_revision="donor-rev")

    pinned = [(str(base), "base-rev"), (str(donor), "donor-rev")]
    assert [(call.args[0], call.kwargs["revision"]) for call in tokenizers.call_args_list] == pinned
    assert [call.args for call in weights.call_args_list] == pinned


def test_a_rewrite_that_reads_back_otherwise_publishes_no_shard_and_leaves_no_stage(tmp_path, base, monkeypatch):
    donor, out = _single_file_donor(tmp_path / "donor"), tmp_path / "out"
    real_save = token_rows.save_safetensors_file

    def zeroing_head(tensors, path, **kwargs):
        if "lm_head.weight" in tensors:
            tensors = {**tensors, "lm_head.weight": torch.zeros_like(tensors["lm_head.weight"])}
        real_save(tensors, path, **kwargs)

    monkeypatch.setattr(token_rows, "save_safetensors_file", zeroing_head)

    with pytest.raises(RuntimeError, match=r"failed verification at .*\['lm_head\.weight'\] read back otherwise"):
        copy_token_rows(str(base), str(donor), TOKENS, str(out))

    assert not [name for name in os.listdir(out) if name.startswith(".")], "a staged shard was left behind"
    published = set(os.listdir(out)) & set(SHARDS)
    assert published == {UNTOUCHED}, f"a rewritten shard was published before every rewrite verified: {published}"


@pytest.mark.parametrize(
    ("donor_specials", "token", "base_ids", "donor_ids"),
    [
        (TOKENS, "hello world", [2, 3], [2, 3]),
        (("<tool_call>", "<|im_end|>", "</tool_call>"), "<|im_end|>", [4], [5]),
    ],
    ids=["several ids", "another id in the donor"],
)
def test_a_token_that_is_not_one_id_the_same_in_both_tokenizers_is_refused_naming_both_encodings(
    tmp_path, base, donor_specials, token, base_ids, donor_ids
):
    donor = _single_file_donor(tmp_path / "donor", tokenizer=_tokenizer(donor_specials))
    out = tmp_path / "out"
    refusal = f"{token!r} encodes to {base_ids} in {base} and to {donor_ids} in {donor}"

    with pytest.raises(ValueError, match=re.escape(refusal)):
        copy_token_rows(str(base), str(donor), ["</tool_call>", token], str(out))

    assert not out.exists()


def test_a_token_past_the_configs_vocab_size_is_refused_before_anything_is_written(tmp_path):
    """A token the tokenizer gained after the release, which no row of its weights holds."""
    late = "<added_late>"
    tokenizer = _tokenizer((*TOKENS, *(f"<reserved_{index}>" for index in range(VOCAB_SIZE - 7)), late))
    assert tokenizer.convert_tokens_to_ids(late) == VOCAB_SIZE, "premise: the token's id is the first past the rows"
    base = _write_checkpoint(tmp_path / "base", _tensors(0), tokenizer=tokenizer)
    donor, out = _single_file_donor(tmp_path / "donor", tokenizer=tokenizer), tmp_path / "out"

    with pytest.raises(ValueError, match=re.escape(f"['{late}'] encode to ids past the {VOCAB_SIZE} rows")):
        copy_token_rows(str(base), str(donor), [*TOKENS, late], str(out))

    assert not out.exists()


def test_a_base_with_no_floating_point_tensor_of_vocab_size_rows_is_refused_before_anything_is_written(tmp_path):
    # Its one tensor of vocab_size rows is an integer table, which holds no learned row of a token.
    tensors = {key: tensor for key, tensor in _tensors(0).items() if key in ("model.token_types", "model.norm.weight")}
    base = _write_checkpoint(tmp_path / "base", tensors, shards={SAFETENSORS_WEIGHTS_FILE: tuple(tensors)})
    donor, out = _single_file_donor(tmp_path / "donor"), tmp_path / "out"

    with pytest.raises(ValueError, match=re.escape(f"has its config's vocab_size ({VOCAB_SIZE}) rows, so no weight")):
        copy_token_rows(str(base), str(donor), TOKENS, str(out))

    assert not out.exists()


@pytest.mark.parametrize("on_hub", [False, True], ids=["local", "hub"])
def test_a_donor_saved_as_per_rank_ep_shards_is_refused_before_anything_is_written(
    tmp_path, base, monkeypatch, on_hub
):
    if on_hub:
        donor_id, donor = REPO, _hub_donor(tmp_path, monkeypatch, _tensors(1))
    else:
        donor = _write_checkpoint(tmp_path / "donor", _tensors(1))
        donor_id = str(donor)
    index = json.loads((donor / SAFETENSORS_INDEX_FILE).read_text())
    index["metadata"] = ep_sharded_index_metadata(total_size=0, ep_size=2)
    (donor / SAFETENSORS_INDEX_FILE).write_text(json.dumps(index))
    out = tmp_path / "out"

    with pytest.raises(ValueError, match="is a per-rank sharded checkpoint"):
        copy_token_rows(str(base), donor_id, TOKENS, str(out))

    assert not out.exists()


@pytest.mark.parametrize(
    ("lm_head", "refusal"),
    [
        (None, "holds no lm_head.weight, a weight the base indexes by token id"),
        (
            torch.zeros(VOCAB_SIZE, HIDDEN_SIZE + 1, dtype=torch.bfloat16),
            "stores lm_head.weight as BF16 [12, 9] and the base as BF16 [12, 8]",
        ),
        (torch.zeros(VOCAB_SIZE, HIDDEN_SIZE), "stores lm_head.weight as F32 [12, 8] and the base as BF16 [12, 8]"),
    ],
    ids=["missing", "shape", "dtype"],
)
def test_a_donor_weight_missing_or_of_another_shape_or_dtype_is_refused_before_anything_is_written(
    tmp_path, base, lm_head, refusal
):
    tensors = {key: tensor for key, tensor in _tensors(1).items() if key != "lm_head.weight"}
    donor = _single_file_donor(
        tmp_path / "donor", tensors if lm_head is None else {**tensors, "lm_head.weight": lm_head}
    )
    out = tmp_path / "out"

    with pytest.raises(ValueError, match=re.escape(refusal)):
        copy_token_rows(str(base), str(donor), TOKENS, str(out))

    assert not out.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
