"""The replay table: real Spark runs of every (scenario, configuration) cell of an action space, which rewards and
scores look up instead of running Spark. On disk a table is a directory holding ``table.json`` (the action space, the
scenarios and the recorder's metadata) and ``runs.jsonl`` (one run per line)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal, get_args

from scripts.environments.spark_recovery.action_space import ActionSpace, configuration_key

TABLE_FILE = "table.json"
RUNS_FILE = "runs.jsonl"

RunStatus = Literal["success", "failed", "timeout", "wrong_output"]


@dataclass(frozen=True)
class Scenario:
    """One instance of job template ``job``: the ``description`` a model reads, and the ``parameters`` (scale, skew,
    ...) the recorder built it from, which a model never sees."""

    scenario_id: str
    job: str
    description: str
    parameters: Mapping[str, object]

    def __post_init__(self) -> None:
        if not all(isinstance(text, str) and text for text in (self.scenario_id, self.job, self.description)):
            raise ValueError(f"scenario {self.scenario_id!r}: scenario_id, job and description are non-empty strings")
        if not isinstance(self.parameters, Mapping):
            raise ValueError(f"scenario {self.scenario_id!r}: parameters map names to values")


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


@dataclass(frozen=True)
class RunRecord:
    """One recorded run of a cell: its ``repeat``, ``status``, wall time ``elapsed_s``, the error it reported (None
    where it reported none) and its runtime ``metrics``, name to number or string, in recorded order."""

    scenario_id: str
    configuration: Mapping[str, str]
    repeat: int
    status: RunStatus
    elapsed_s: float
    error_class: str | None
    error_summary: str | None
    metrics: Mapping[str, float | int | str]

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_id, str):
            raise ValueError(f"scenario_id {self.scenario_id!r} is not a string")
        if self.status not in get_args(RunStatus):
            raise ValueError(f"status {self.status!r} is not one of {get_args(RunStatus)}")
        if not (_is_number(self.elapsed_s) and math.isfinite(self.elapsed_s) and self.elapsed_s >= 0):
            raise ValueError(f"elapsed_s {self.elapsed_s!r} is not a finite, non-negative number of seconds")
        if self.succeeded and self.elapsed_s == 0:
            raise ValueError("a successful run took 0 s, and a score divides by a successful run's elapsed_s")
        if not (isinstance(self.repeat, int) and not isinstance(self.repeat, bool) and self.repeat >= 0):
            raise ValueError(f"repeat {self.repeat!r} is not a non-negative integer")
        if not all(text is None or isinstance(text, str) for text in (self.error_class, self.error_summary)):
            raise ValueError("error_class and error_summary are strings or None")
        if not (
            isinstance(self.metrics, Mapping)
            and all(isinstance(value, str) or _is_number(value) for value in self.metrics.values())
        ):
            raise ValueError(f"metrics {self.metrics!r} do not map each name to a number or a string")

    @property
    def succeeded(self) -> bool:
        return self.status == "success"


def draw_key(seed: int, *parts: str) -> str:
    """The key of one seeded draw: the seed, then what is drawn for, joined by ``|``."""
    return "|".join((str(seed), *parts))


def draw_number(key: str) -> int:
    """The number draw key ``key`` draws: its sha256 digest read as a big-endian integer, the same in every process
    and every Python version, unlike ``hash`` or ``random``."""
    return int.from_bytes(hashlib.sha256(key.encode()).digest(), "big")


def _index_cells(
    space: ActionSpace, scenario_ids: Collection[str], runs: Sequence[RunRecord], source: str
) -> dict[tuple[str, str], tuple[RunRecord, ...]]:
    """The runs of each (scenario id, configuration key) cell, ordered by repeat. Raises naming a run by its 1-based
    position after ``source`` when its scenario is unknown, its configuration is off the grid or it repeats the
    (scenario, configuration, repeat) of an earlier run, and naming the scenario when one of its cells holds no run."""
    cells: dict[tuple[str, str], list[RunRecord]] = {}
    positions: dict[tuple[str, str, int], int] = {}
    for position, run in enumerate(runs, start=1):
        where = f"{source}:{position}"
        if run.scenario_id not in scenario_ids:
            raise ValueError(f"{where}: unknown scenario {run.scenario_id!r}")
        try:
            key = configuration_key(space.validate_configuration(run.configuration))
        except ValueError as error:
            raise ValueError(f"{where}: configuration off the action space: {error}") from error
        first = positions.setdefault((run.scenario_id, key, run.repeat), position)
        if first != position:
            raise ValueError(
                f"{where}: duplicate of {source}:{first}, repeat {run.repeat} of scenario {run.scenario_id!r} at {key}"
            )
        cells.setdefault((run.scenario_id, key), []).append(run)
    keys = [configuration_key(configuration) for configuration in space.configurations()]
    for scenario_id in scenario_ids:
        if missing := [key for key in keys if (scenario_id, key) not in cells]:
            raise ValueError(
                f"{source}: scenario {scenario_id!r} has no run of {len(missing)} of the action space's "
                f"configurations, the first {missing[0]}"
            )
    return {cell: tuple(sorted(cell_runs, key=lambda run: run.repeat)) for cell, cell_runs in cells.items()}


def _best_times(space: ActionSpace, runs: Sequence[RunRecord]) -> dict[tuple[str, str], float]:
    """The shortest elapsed_s of a successful run of a configuration within each (scenario id, budget) that has one."""
    budgets = space.budgets
    best: dict[tuple[str, str], float] = {}
    for run in runs:
        if not run.succeeded:
            continue
        for budget in budgets:
            if space.is_within_budget(run.configuration, budget):
                cell = (run.scenario_id, budget)
                best[cell] = min(best.get(cell, math.inf), run.elapsed_s)
    return best


class ReplayTable:
    """A complete replay table: ``runs`` hold at least one run of every configuration of ``space`` for every
    scenario. Construction checks every run and names a bad one by its 1-based position after ``source``, which a
    loaded table sets to its ``runs.jsonl``, so the position is the file's line."""

    def __init__(
        self,
        space: ActionSpace,
        scenarios: Sequence[Scenario],
        runs: Sequence[RunRecord],
        recorder: Mapping[str, object] | None = None,
        source: str = "runs",
    ) -> None:
        self.space = space
        self.scenarios: dict[str, Scenario] = {}
        for scenario in scenarios:
            if scenario.scenario_id in self.scenarios:
                raise ValueError(f"scenario {scenario.scenario_id!r} appears twice")
            self.scenarios[scenario.scenario_id] = scenario
        self.runs = tuple(runs)
        self.recorder = dict(recorder or {})
        self._cells = _index_cells(space, self.scenarios.keys(), self.runs, source)
        self._best_times = _best_times(space, self.runs)

    def require_scenario(self, scenario_id: str) -> Scenario:
        """The scenario ``scenario_id``; raises KeyError when the table has none."""
        if scenario_id not in self.scenarios:
            raise KeyError(f"no scenario {scenario_id!r} in the replay table")
        return self.scenarios[scenario_id]

    def cell_runs(self, scenario_id: str, configuration: Mapping[str, str]) -> tuple[RunRecord, ...]:
        """Every run of the cell, ordered by repeat; raises on an unknown scenario or a configuration off the grid."""
        self.require_scenario(scenario_id)
        return self._cells[(scenario_id, configuration_key(self.space.validate_configuration(configuration)))]

    def sample_run(self, scenario_id: str, configuration: Mapping[str, str], draw_key: str) -> RunRecord:
        """The cell's run at index :func:`draw_number` of ``draw_key`` modulo its run count: the same run for the same
        key in every process."""
        runs = self.cell_runs(scenario_id, configuration)
        return runs[draw_number(draw_key) % len(runs)]

    def best_time(self, scenario_id: str, budget: str) -> float | None:
        """The shortest elapsed_s of a successful run of a configuration within ``budget``; None when no such run
        succeeded, which makes the scenario unfixable at that budget."""
        self.require_scenario(scenario_id)
        self.space.validate_budget(budget)
        return self._best_times.get((scenario_id, budget))


def save_replay_table(table: ReplayTable, directory: Path) -> None:
    """Write ``table`` to ``directory`` as :data:`TABLE_FILE` and :data:`RUNS_FILE`; refuses to replace either."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in (TABLE_FILE, RUNS_FILE):
        if (directory / name).exists():
            raise FileExistsError(f"{directory / name} exists: save a replay table to a directory that holds none")
    document = {
        "action_space": {name: list(values) for name, values in table.space.parameters.items()},
        "scenarios": [asdict(scenario) for scenario in table.scenarios.values()],
        "recorder": table.recorder,
    }
    (directory / TABLE_FILE).write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    lines = "".join(json.dumps(asdict(run)) + "\n" for run in table.runs)
    (directory / RUNS_FILE).write_text(lines, encoding="utf-8")


def _decode_record[Record: (Scenario, RunRecord)](kind: type[Record], entry: object) -> Record:
    """A ``kind`` from a JSON object holding exactly its fields."""
    names = [field.name for field in fields(kind)]
    if not isinstance(entry, dict) or set(entry) != set(names):
        raise ValueError(f"a {kind.__name__} is a JSON object holding exactly {names}")
    return kind(**entry)


def load_replay_table(directory: Path) -> ReplayTable:
    """The table saved in ``directory``, every run checked as :class:`ReplayTable` checks it. Raises naming the file
    and line of the first bad run, or the scenario whose grid is incomplete."""
    table_path, runs_path = directory / TABLE_FILE, directory / RUNS_FILE
    shapes = {"action_space": dict, "scenarios": list, "recorder": dict}
    try:
        document = json.loads(table_path.read_text(encoding="utf-8"))
        if not (
            isinstance(document, dict)
            and set(document) == set(shapes)
            and all(isinstance(document[key], shape) for key, shape in shapes.items())
        ):
            raise ValueError("it holds exactly an action_space object, a scenarios list and a recorder object")
        space = ActionSpace(document["action_space"])
        scenarios = [_decode_record(Scenario, entry) for entry in document["scenarios"]]
    except ValueError as error:
        raise ValueError(f"{table_path}: {error}") from error
    runs = []
    for number, line in enumerate(runs_path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            runs.append(_decode_record(RunRecord, json.loads(line)))
        except ValueError as error:
            raise ValueError(f"{runs_path}:{number}: {error}") from error
    return ReplayTable(space, scenarios, runs, document["recorder"], source=str(runs_path))
