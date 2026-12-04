"""The items of a replay table: a scenario, a start configuration none of whose runs succeeded, and an executor-memory
budget to recover it within, built for every scenario or for chosen ones."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from scripts.environments.spark_recovery.action_space import configuration_key
from scripts.environments.spark_recovery.replay_table import ReplayTable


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


def build_items(table: ReplayTable, *, scenario_ids: Collection[str] | None = None) -> list[Item]:
    """One item per scenario (in table order, among ``scenario_ids``, every scenario when None), budget (smallest
    first) and configuration within the budget (in grid order) none of whose runs succeeded. Raises on an id that
    names no scenario."""
    if scenario_ids is not None and (unknown := set(scenario_ids) - table.scenarios.keys()):
        raise ValueError(f"the replay table has no scenario {sorted(unknown)}")
    space = table.space
    return [
        Item(scenario.scenario_id, configuration, budget)
        for scenario in table.scenarios.values()
        if scenario_ids is None or scenario.scenario_id in scenario_ids
        for budget in space.budgets
        for configuration in space.configurations()
        if space.is_within_budget(configuration, budget)
        and not any(run.succeeded for run in table.cell_runs(scenario.scenario_id, configuration))
    ]
