"""The split of a replay table's scenarios into the train scenarios training data is built from and the held-out
scenarios the eval draws its items from, read from a JSON file ``{"train": [ids], "heldout": [ids]}``. A scenario of
the table in neither list is reserved, and nothing uses it."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

from scripts.environments.spark_recovery.replay_table import ReplayTable


@dataclass(frozen=True)
class ScenarioSplit:
    """The ``train`` and the ``heldout`` scenario ids: neither list empty, no id in both or twice in one."""

    train: tuple[str, ...]
    heldout: tuple[str, ...]

    def __post_init__(self) -> None:
        for field in fields(self):
            ids = getattr(self, field.name)
            if not (isinstance(ids, tuple) and ids and all(isinstance(scenario_id, str) for scenario_id in ids)):
                raise ValueError(f"the {field.name} list is a non-empty list of scenario ids, not {ids!r}")
            if repeated := sorted({scenario_id for scenario_id in ids if ids.count(scenario_id) > 1}):
                raise ValueError(f"the {field.name} list names {repeated} more than once")
        if shared := sorted(set(self.train) & set(self.heldout)):
            raise ValueError(f"{shared} are in both the train and the heldout list")


def load_scenario_split(path: Path, table: ReplayTable) -> ScenarioSplit:
    """The split in the JSON file at ``path``, an object holding exactly a ``train`` and a ``heldout`` list of
    scenario ids. Raises naming the file unless it is a valid :class:`ScenarioSplit` of scenarios of ``table``."""
    names = [field.name for field in fields(ScenarioSplit)]
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not (isinstance(document, dict) and set(document) == set(names)):
            raise ValueError(f"a split is a JSON object holding exactly the lists {names}")
        lists = [document[name] for name in names]
        split = ScenarioSplit(*(tuple(ids) if isinstance(ids, list) else ids for ids in lists))
        if unknown := sorted({*split.train, *split.heldout} - table.scenarios.keys()):
            raise ValueError(f"{unknown} are not scenarios of the replay table")
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    return split
