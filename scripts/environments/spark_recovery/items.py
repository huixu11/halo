"""The items of a replay table: a scenario, a start configuration none of whose runs succeeded, and an executor-memory
budget to recover it within. Items are built for chosen scenarios or job templates and sampled by seed."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from scripts.environments.spark_recovery.action_space import configuration_key
from scripts.environments.spark_recovery.replay_table import ReplayTable, draw_key, draw_number


@dataclass(frozen=True)
class Item:
    """Recover scenario ``scenario_id`` from ``start_config``, none of whose runs succeeded, within executor memory
    ``budget``."""

    scenario_id: str
    start_config: Mapping[str, str]
    budget: str

    @property
    def item_id(self) -> str:
        """The scenario id, the budget and the start configuration's key, joined by ``|``."""
        return f"{self.scenario_id}|{self.budget}|{configuration_key(self.start_config)}"


def build_items(
    table: ReplayTable, jobs: Collection[str] | None = None, *, scenario_ids: Collection[str] | None = None
) -> list[Item]:
    """One item per scenario (in table order, of a job template in ``jobs`` and among ``scenario_ids``, either of any
    when None), budget (smallest first) and configuration within the budget (in grid order) none of whose runs
    succeeded. Raises on a job no scenario belongs to and on an id that names no scenario."""
    if jobs is not None and (unknown := set(jobs) - {scenario.job for scenario in table.scenarios.values()}):
        raise ValueError(f"no scenario of the replay table belongs to job {sorted(unknown)}")
    if scenario_ids is not None and (unknown := set(scenario_ids) - table.scenarios.keys()):
        raise ValueError(f"the replay table has no scenario {sorted(unknown)}")
    space = table.space
    return [
        Item(scenario.scenario_id, configuration, budget)
        for scenario in table.scenarios.values()
        if (jobs is None or scenario.job in jobs) and (scenario_ids is None or scenario.scenario_id in scenario_ids)
        for budget in space.budgets
        for configuration in space.configurations()
        if space.is_within_budget(configuration, budget)
        and not any(run.succeeded for run in table.cell_runs(scenario.scenario_id, configuration))
    ]


def sample_items(items: Sequence[Item], count: int, seed: int) -> list[Item]:
    """The first ``count`` of ``items`` ordered by :func:`draw_number` of ``draw_key(seed, item_id)``: a sample
    without replacement that neither the order of ``items`` nor the Python version changes. Raises when there are
    fewer."""
    if not 0 <= count <= len(items):
        raise ValueError(f"cannot sample {count} items from a pool of {len(items)}")
    return sorted(items, key=lambda item: draw_number(draw_key(seed, item.item_id)))[:count]
