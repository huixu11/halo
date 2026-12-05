"""The published Spark recovery replay table, a dataset on the Hugging Face Hub pinned to one commit, and the table
directory a command reads: the one it is given, else the published table's, downloaded with no token."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

TABLE_DATASET = "huixuhsu/spark-failure-recovery"
# A commit, never a branch or a tag, so the table cannot move under results already scored on it.
TABLE_REVISION = "53442347d77bd49e9a1401e5b058184c6bdfefc2"
TABLE_FOLDER = "table"
TABLE_HELP = (
    f"The replay table's directory (default: the published table, the Hugging Face dataset {TABLE_DATASET} at a "
    "pinned commit)."
)


def resolve_table_dir(table: Path | None) -> Path:
    """``table`` when given; else the published table's directory: the :data:`TABLE_FOLDER` folder of the Hub cache's
    snapshot of :data:`TABLE_DATASET` at :data:`TABLE_REVISION`, that folder's files alone downloaded into it when the
    cache lacks them. A failed download raises huggingface_hub's error."""
    if table is not None:
        return table
    # token=False sends none even where one is configured, so every run reads the table as one with no Hub login does.
    snapshot = snapshot_download(
        TABLE_DATASET, repo_type="dataset", revision=TABLE_REVISION, allow_patterns=[f"{TABLE_FOLDER}/*"], token=False
    )
    return Path(snapshot) / TABLE_FOLDER
