"""Copy named tokens' rows of every vocabulary-indexed weight from a donor checkpoint into a copy of a base, for a base
release that never trained them, rewriting only the shards that hold such a weight."""

import functools
import logging
import os
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from halo.checkpoint.atomic import save_safetensors_file
from halo.checkpoint.format import SAFETENSORS_METADATA
from halo.checkpoint.reading import (
    SAFETENSORS_FLOAT_DTYPES,
    checkpoint_shard_files,
    ep_sharded_checkpoint_reason,
    is_ep_sharded_checkpoint,
    read_checkpoint_config,
    reject_partial_checkpoint,
    resolve_checkpoint_weights,
)
from halo.checkpoint.tools.offline_export import (
    preflight_resource_warning,
    reject_in_place_conversion,
    resolve_checkpoint_source,
)
from halo.checkpoint.tools.shard_rewrite import save_rewritten_checkpoint
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer

logger = logging.getLogger(__name__)


def _load_tokenizer(checkpoint: str, revision: str | None):
    """``checkpoint``'s tokenizer, with remote code off. Raises ValueError when none loads."""
    processing_class = load_processing_class(checkpoint, revision=revision)
    if processing_class is None:
        raise ValueError(
            f"No tokenizer loads from {checkpoint} with remote code off: the warning above gives the reason, a missing "
            f"tokenizer file, one that needs remote code or a failed fetch. A token's rows are found by the id it "
            f"encodes to, so name a checkpoint whose own tokenizer loads without remote code."
        )
    return resolve_tokenizer(processing_class)


def _token_ids(
    tokens: Sequence[str], model_id: str, revision: str | None, donor_id: str, donor_revision: str | None
) -> list[int]:
    """The id each of ``tokens`` encodes to, without special tokens added, in both checkpoints' tokenizers. Raises
    ValueError naming a token that is not one id, the same in both, with both encodings."""
    base, donor = _load_tokenizer(model_id, revision), _load_tokenizer(donor_id, donor_revision)
    ids = []
    for token in tokens:
        in_base = base.encode(token, add_special_tokens=False)
        in_donor = donor.encode(token, add_special_tokens=False)
        if len(in_base) != 1 or in_base != in_donor:
            raise ValueError(
                f"{token!r} encodes to {in_base} in {model_id} and to {in_donor} in {donor_id}: rows are copied only "
                f"for a token that is one id, the same in both tokenizers. Name a token both hold whole, such as a "
                f"special token, and a donor with the base's tokenizer."
            )
        ids.append(in_base[0])
    return ids


def _vocab_size(checkpoint: Path) -> int:
    """The vocabulary size ``checkpoint``'s config declares, a composite's text config's first."""
    config = read_checkpoint_config(str(checkpoint))
    for level in (config.get("text_config") or {}, config):
        if isinstance(level.get("vocab_size"), int):
            return level["vocab_size"]
    raise ValueError(
        f"The config.json of {checkpoint} declares no vocab_size, which picks out the token-indexed weights: set it "
        f"to the embedding's row count (a composite's in its text_config)."
    )


def _vocabulary_weights(shards: Sequence[str], vocab_size: int) -> dict[str, dict[str, tuple[list[int], str]]]:
    """``{shard path: {key: (shape, dtype)}}`` of every floating-point tensor whose first dimension is
    ``vocab_size``, for each shard holding one, read from the headers alone."""
    found = {}
    for shard in shards:
        with safe_open(shard, framework="pt") as reader:
            headers = {key: reader.get_slice(key) for key in reader.keys()}  # noqa: SIM118 - not a mapping
            weights = {
                key: (header.get_shape(), header.get_dtype())
                for key, header in headers.items()
                if header.get_dtype() in SAFETENSORS_FLOAT_DTYPES and header.get_shape()[:1] == [vocab_size]
            }
        if weights:
            found[shard] = weights
    return found


def _donor_rows(
    donor: Path, headers: dict[str, tuple[list[int], str]], token_ids: list[int]
) -> dict[str, torch.Tensor]:
    """``{key: the donor's rows at token_ids}`` for each key of ``headers`` (``{key: (shape, dtype)}``, the base's),
    read row by row. Raises ValueError when the donor lacks a key or stores it at another shape or dtype."""
    weight_map = resolve_checkpoint_weights(str(donor)).require_safetensors("weights").weight_map
    rows = {}
    for key, (shape, dtype) in headers.items():
        if key not in weight_map:
            raise ValueError(
                f"The donor {donor} holds no {key}, a weight the base indexes by token id: name a donor of the "
                f"base's architecture."
            )
        with safe_open(os.path.join(donor, weight_map[key]), framework="pt") as reader:
            header = reader.get_slice(key)
            if (header.get_shape(), header.get_dtype()) != (shape, dtype):
                raise ValueError(
                    f"The donor stores {key} as {header.get_dtype()} {header.get_shape()} and the base as {dtype} "
                    f"{shape}: rows are copied only between weights of one shape and dtype, so name a donor of the "
                    f"base's architecture stored in its dtype."
                )
            rows[key] = torch.cat([header[token_id : token_id + 1] for token_id in token_ids])
    return rows


def _write_patched_shard(shard: str, rows: dict[str, torch.Tensor], token_ids: list[int], staged: Path) -> None:
    """``shard`` with ``rows`` (``{key: donor rows}``) at ``token_ids`` of their weights, written to ``staged`` and
    verified there: every tensor read back equals the patched one, and each patched weight's rows the donor's."""
    tensors = load_file(shard, device="cpu")
    index = torch.tensor(token_ids)
    for key, donor_rows in rows.items():
        tensors[key][index] = donor_rows
    save_safetensors_file(tensors, staged, metadata=SAFETENSORS_METADATA)
    with safe_open(str(staged), framework="pt") as written:
        stored = set(written.keys())  # noqa: SIM118 - not a mapping
        failed = sorted(stored ^ set(tensors))
        for key in sorted(stored & set(tensors)):
            tensor = written.get_tensor(key)
            if not torch.equal(tensor, tensors[key]) or (key in rows and not torch.equal(tensor[index], rows[key])):
                failed.append(key)
    if failed:
        raise RuntimeError(
            f"The rewrite of {os.path.basename(shard)} failed verification at {staged}: {failed[:3]} read back "
            f"otherwise than written, so no shard was published. Re-run it; a repeat points at the output volume."
        )


def copy_token_rows(
    model_id: str,
    donor_id: str,
    tokens: Sequence[str],
    output_dir: str,
    *,
    revision: str | None = None,
    donor_revision: str | None = None,
) -> list[str]:
    """Write ``output_dir`` as a copy of the checkpoint ``model_id`` whose rows of ``tokens`` in every
    vocabulary-indexed weight, a floating-point tensor whose first dimension is the config's ``vocab_size``, are the
    checkpoint ``donor_id``'s; returns the names of those weights. Raises ValueError before anything is written when a
    token is not one id, the same in both tokenizers, inside ``vocab_size``, when the base holds no such weight, or
    when the donor is saved as per-rank EP shards, lacks such a weight or stores it at another shape or dtype."""
    if not tokens:
        raise ValueError("Name at least one token whose rows to copy.")
    for checkpoint in (model_id, donor_id):
        reject_partial_checkpoint(checkpoint)
        reject_in_place_conversion(checkpoint, output_dir)
    # First, so a misspelled token fails before any weight is fetched.
    token_ids = _token_ids(tokens, model_id, revision, donor_id, donor_revision)

    source = Path(resolve_checkpoint_source(model_id, revision))
    reject_partial_checkpoint(str(source))
    reject_in_place_conversion(str(source), output_dir)
    vocab_size = _vocab_size(source)
    if beyond := [token for token, token_id in zip(tokens, token_ids, strict=True) if token_id >= vocab_size]:
        raise ValueError(
            f"{beyond} encode to ids past the {vocab_size} rows the config of {model_id} declares, so no weight holds "
            f"a row of them: name tokens inside the base's vocabulary, or grow its embedding to its tokenizer first."
        )
    shards = checkpoint_shard_files(str(source))
    weights = _vocabulary_weights(shards, vocab_size)
    if not weights:
        raise ValueError(
            f"No floating-point tensor of {model_id} has its config's vocab_size ({vocab_size}) rows, so no weight "
            f"is indexed by token id: set vocab_size (a composite's in its text_config) to the embedding's row count, "
            f"or convert a quantized checkpoint to bf16 first."
        )
    headers = {key: header for shard_weights in weights.values() for key, header in shard_weights.items()}

    donor = Path(resolve_checkpoint_source(donor_id, donor_revision, keys=headers.keys()))
    if is_ep_sharded_checkpoint(str(donor)):
        raise ValueError(ep_sharded_checkpoint_reason(str(donor)))
    reject_in_place_conversion(str(donor), output_dir)
    rows = _donor_rows(donor, headers, token_ids)
    named = ", ".join(f"{token!r} (id {token_id})" for token, token_id in zip(tokens, token_ids, strict=True))
    logger.info(f"Copying {donor_id}'s rows of {named} into {', '.join(sorted(headers))} of {model_id}")

    # One rewritten shard is resident at a time, twice over while it is serialized.
    preflight_resource_warning(
        "copy_token_rows",
        output_dir,
        disk_bytes=sum(os.path.getsize(shard) for shard in shards),
        ram_bytes=2 * max(os.path.getsize(shard) for shard in weights),
    )
    writers = {
        os.path.basename(shard): functools.partial(
            _write_patched_shard, shard, {key: rows[key] for key in shard_weights}, token_ids
        )
        for shard, shard_weights in weights.items()
    }
    save_rewritten_checkpoint(source, Path(output_dir), writers, include_resume_sidecars=False)
    logger.info(f"Wrote {output_dir}: the copied rows verified in {len(weights)} rewritten shard(s).")
    return sorted(headers)
