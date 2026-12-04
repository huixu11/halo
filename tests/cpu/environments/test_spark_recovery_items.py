"""Spark recovery items: one per scenario, budget and start configuration within it none of whose runs succeeded, built
for chosen job templates or scenarios, with a stable id, and sampled by the sha256 draw of the seed and the item id."""

import pytest

from scripts.environments.spark_recovery.items import Item, build_items, sample_items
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


def test_items_are_split_by_job_template():
    table = _table()
    assert _cells(build_items(table, {"join"})) == JOIN_ITEMS
    assert _cells(build_items(table, {"scan"})) == SCAN_ITEMS
    assert build_items(table, set()) == []
    with pytest.raises(ValueError, match=r"no scenario of the replay table belongs to job \['sort'\]"):
        build_items(table, {"join", "sort"})


def test_items_are_built_for_chosen_scenarios_in_table_order():
    table = _table()
    assert _cells(build_items(table, scenario_ids={"b"})) == SCAN_ITEMS
    assert _cells(build_items(table, scenario_ids=["b", "a"])) == JOIN_ITEMS + SCAN_ITEMS
    assert build_items(table, scenario_ids=set()) == []
    assert _cells(build_items(table, {"join"}, scenario_ids={"a", "b"})) == JOIN_ITEMS, "both selections apply"
    assert build_items(table, {"scan"}, scenario_ids={"a"}) == []
    with pytest.raises(ValueError, match=r"the replay table has no scenario \['z'\]"):
        build_items(table, scenario_ids={"a", "z"})


def test_an_item_id_is_stable_and_tells_items_apart():
    items = build_items(_table())
    assert len({item.item_id for item in items}) == len(items) == 18
    start = config("512m", "4")
    reordered = dict(reversed(start.items()))
    assert Item("a", reordered, "1g").item_id == Item("a", start, "1g").item_id
    assert Item("a", start, "1g").item_id != Item("a", start, "2g").item_id


def test_a_sample_takes_the_items_whose_draw_comes_first():
    """At seed 1 an item draws sha256 of "1|" and its id, such as
    ``1|a|2g|{"spark.executor.memory":"1g","spark.sql.shuffle.partitions":"4"}``. The seven join items' digests begin
    2c133d1f (budget 2g, start 1g/4), 31c36c64 (2g, 2g/200), 36950a8f (512m, 512m/4), 69515eff (2g, 2g/4), 72dfb20f
    (1g, 512m/4), af1da7b1 (1g, 1g/4) and bcbe2634 (2g, 512m/4)."""
    join = build_items(_table(), {"join"})
    assert _cells(sample_items(join, 3, seed=1)) == [
        ("a", "2g", "1g", "4"),
        ("a", "2g", "2g", "200"),
        ("a", "512m", "512m", "4"),
    ]


def test_a_seeded_sample_is_drawn_without_replacement():
    items = build_items(_table())
    sample = sample_items(items, 6, seed=3)
    assert sample == sample_items(items, 6, seed=3)
    assert sample != sample_items(items, 6, seed=4)
    assert len({item.item_id for item in sample}) == 6
    assert all(item in items for item in sample)
    assert sample == sample_items(items[::-1], 6, seed=3), "the pool's order does not change the sample"
    assert sample == sample_items(items, 7, seed=3)[:6], "a larger sample only adds items"
    assert sorted(item.item_id for item in sample_items(items, 18, seed=3)) == sorted(item.item_id for item in items)
    assert sample_items(items, 0, seed=3) == []
    for count in (19, -1):
        with pytest.raises(ValueError, match=f"cannot sample {count} items from a pool of 18"):
            sample_items(items, count, seed=3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
