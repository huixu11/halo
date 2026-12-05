"""A stand-in for the Hugging Face Hub download of the published Spark recovery replay table, serving a snapshot
directory a test saved its table in, with no network."""

from pathlib import Path

import pytest

from scripts.environments.spark_recovery import published_table


class TableDownload:
    """Stands in for ``snapshot_download``: records each call's positional and keyword arguments and returns
    ``snapshot``, the directory whose table folder holds the table a test serves."""

    def __init__(self, snapshot: Path):
        self.snapshot = snapshot
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs) -> str:
        self.calls.append((args, kwargs))
        return str(self.snapshot)


def patch_table_download(monkeypatch: pytest.MonkeyPatch, snapshot: Path) -> TableDownload:
    """Replaces the published table's download with a :class:`TableDownload` of ``snapshot`` and returns it."""
    download = TableDownload(snapshot)
    monkeypatch.setattr(published_table, "snapshot_download", download)
    return download
