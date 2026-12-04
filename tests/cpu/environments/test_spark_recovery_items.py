"""Spark recovery items: one per scenario, budget and start configuration within it none of whose runs succeeded, built
for chosen scenarios, with a stable id."""

import pytest

from scripts.environments.spark_recovery.items import Item, build_items
from scripts.environments.spark_recovery.replay_table import ReplayTable
from tests.cpu.environments.spark_recovery_tables import SMALL_SPACE, build_runs, config, scenario


def _table() -> ReplayTable:
    """Join scenario a fails in every way at some cells and succeeds at others; scan scenario b succeeds only at
    2g/200."""
    join = build_runs(
        "a",
        {
            ("512m", "4"): [("failed", 30.0), ("failed", 31.0)],
            ("512m", "200"): [("failed", 30.0), ("success", 20.0)],
            ("1g", "4"): [("timeout", 600.0)],
            ("1g", "200"): [("success", 10.0)],
            ("2g", "4"): [("wrong_output", 15.0)],
            ("2g", "200"): [("failed", 40.0)],
        },
    )
    failing = {
        (memory, partitions): [("failed", 5.0)] for memory in ("512m", "1g", "2g") for partitions in ("4", "200")
    }
    scan = build_runs("b", {**failing, ("2g", "200"): [("success", 8.0)]})
    return ReplayTable(SMALL_SPACE, [scenario("a", job="join"), scenario("b", job="scan")], join + scan)


def _cells(items: list[Item]) -> list[tuple[str, str, str, str]]:
    return [(item.scenario_id, item.budget, *item.start_config.values()) for item in items]


JOIN_ITEMS = [
    ("a", "512m", "512m", "4"),
    ("a", "1g", "512m", "4"),
    ("a", "1g", "1g", "4"),
    ("a", "2g", "512m", "4"),
    ("a", "2g", "1g", "4"),
    ("a", "2g", "2g", "4"),
    ("a", "2g", "2g", "200"),
]
SCAN_ITEMS = [
    ("b", "512m", "512m", "4"),
    ("b", "512m", "512m", "200"),
    *(("b", "1g", memory, partitions) for memory in ("512m", "1g") for partitions in ("4", "200")),
    *[("b", "2g", memory, partitions) for memory in ("512m", "1g", "2g") for partitions in ("4", "200")][:-1],
]


def test_items_start_from_every_cell_within_the_budget_none_of_whose_runs_succeeded():
    """A failure, a timeout and a wrong output all leave a cell unsolved; one success among failures solves it."""
    assert _cells(build_items(_table())) == JOIN_ITEMS + SCAN_ITEMS


def test_items_are_built_for_chosen_scenarios_in_table_order():
    table = _table()
    assert _cells(build_items(table, scenario_ids={"b"})) == SCAN_ITEMS
    assert _cells(build_items(table, scenario_ids=["b", "a"])) == JOIN_ITEMS + SCAN_ITEMS
    assert build_items(table, scenario_ids=set()) == []
    with pytest.raises(ValueError, match=r"the replay table has no scenario \['z'\]"):
        build_items(table, scenario_ids={"a", "z"})


def test_an_item_id_is_stable_and_tells_items_apart():
    items = build_items(_table())
    assert len({item.item_id for item in items}) == len(items) == 18
    start = config("512m", "4")
    reordered = dict(reversed(start.items()))
    assert Item("a", reordered, "1g").item_id == Item("a", start, "1g").item_id
    assert Item("a", start, "1g").item_id != Item("a", start, "2g").item_id


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
