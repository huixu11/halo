"""A checkpoint whose named shards are rewritten: every rewrite staged beside its target and verified before any
replaces it, the rest of the checkpoint carried as it is."""

import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path

from halo.checkpoint.atomic import create_staged_file, link_or_copy_file, publish_staged_file
from halo.checkpoint.format import SAFETENSORS_INDEX_FILE
from halo.checkpoint.reading import checkpoint_shard_files
from halo.checkpoint.tools.offline_export import copy_checkpoint_aux_files
from halo.checkpoint.writing import sweep_after_full_save


def publish_rewritten_shards(writers: Mapping[str, Callable[[Path], None]], output_dir: Path) -> None:
    """Stage each shard ``writers`` names under ``output_dir`` through its writer, which writes the staged path it is
    given and raises unless the written file verifies, then rename every stage over its name once all are written. A
    failed writer removes every stage; a failed rename raises RuntimeError naming the stages still to place."""
    staged: dict[str, Path] = {}
    try:
        for name, write in writers.items():
            staged[name] = create_staged_file(output_dir, name)
            write(staged[name])
    except BaseException:
        for path in staged.values():
            path.unlink(missing_ok=True)
        raise
    published = []
    for name, path in staged.items():
        try:
            publish_staged_file(path, output_dir / name)
        except OSError as exc:
            pending = [str(staged[pending_name]) for pending_name in staged if pending_name not in published]
            raise RuntimeError(
                f"Could not publish the rewritten shard {name} to {output_dir} ({exc}). "
                + (f"{published} already carry the rewrite; " if published else "")
                + f"the verified, rewritten shards still to place are {pending} — rename each over its name by hand."
            ) from exc
        published.append(name)


def save_rewritten_checkpoint(
    source: Path, output_dir: Path, writers: Mapping[str, Callable[[Path], None]], *, include_resume_sidecars: bool
) -> None:
    """Write ``output_dir`` as ``source``'s checkpoint with the shards ``writers`` names rewritten (see
    :func:`publish_rewritten_shards`): its other files copied, its other shards linked where the filesystem allows,
    and every weight file the rewrite did not produce removed. ``include_resume_sidecars`` as for
    :func:`copy_checkpoint_aux_files`."""
    os.makedirs(output_dir, exist_ok=True)
    copy_checkpoint_aux_files(str(source), str(output_dir), include_resume_sidecars=include_resume_sidecars)
    for shard in checkpoint_shard_files(str(source)):
        if os.path.basename(shard) not in writers:
            link_or_copy_file(shard, output_dir / os.path.basename(shard))
    if (source / SAFETENSORS_INDEX_FILE).is_file():
        # A fresh mtime: the sweep below breaks an index-versus-single-file tie by it.
        shutil.copyfile(source / SAFETENSORS_INDEX_FILE, output_dir / SAFETENSORS_INDEX_FILE)
    publish_rewritten_shards(writers, output_dir)
    # The rewrite defines the directory: drop weight files it did not produce (an earlier run's shards or file).
    sweep_after_full_save(str(output_dir))
