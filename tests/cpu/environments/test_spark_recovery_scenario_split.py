"""The Spark recovery scenario split: a JSON file naming train and held-out scenarios of a replay table, the two lists
disjoint and neither empty, a scenario in neither list reserved; anything else is refused naming the file. The splits
the package ships train on one list and hold out disjoint scenarios."""

import json

import pytest

from scripts.environments.spark_recovery.replay_table import ReplayTable
from scripts.environments.spark_recovery.scenario_split import ScenarioSplit, load_scenario_split
from scripts.environments.spark_recovery.scenarios import build_scenarios
from tests.cpu.environments.spark_recovery_sources import SPARK_RECOVERY
from tests.cpu.environments.spark_recovery_tables import SMALL_SPACE, build_runs, scenario

FAILING = {(memory, partitions): [("failed", 5.0)] for memory in ("512m", "1g", "2g") for partitions in ("4", "200")}
TABLE = ReplayTable(
    SMALL_SPACE,
    [scenario("a"), scenario("b"), scenario("c")],
    [run for scenario_id in "abc" for run in build_runs(scenario_id, FAILING)],
)
# The splits the eval and training-data commands take with --split.
SHIPPED_SPLITS = SPARK_RECOVERY / "splits"
SCENARIOS = build_scenarios()
SCENARIO_TABLE = ReplayTable(
    SMALL_SPACE, SCENARIOS, [run for each in SCENARIOS for run in build_runs(each.scenario_id, FAILING)]
)


def _write(tmp_path, document):
    path = tmp_path / "split.json"
    path.write_text(document if isinstance(document, str) else json.dumps(document), encoding="utf-8")
    return path


def test_a_split_names_train_and_heldout_scenarios_and_reserves_the_rest(tmp_path):
    split = load_scenario_split(_write(tmp_path, {"heldout": ["c"], "train": ["b", "a"]}), TABLE)
    assert split == ScenarioSplit(train=("b", "a"), heldout=("c",))


@pytest.mark.parametrize(
    ("document", "error"),
    [
        ({"train": ["a"], "heldout": ["b", "d"]}, r"\['d'\] are not scenarios of the replay table"),
        ({"train": ["a", "b"], "heldout": ["c", "b"]}, r"\['b'\] are in both the train and the heldout list"),
        ({"train": [], "heldout": ["b"]}, r"the train list is a non-empty list of scenario ids, not \(\)"),
        ({"train": ["a"], "heldout": []}, r"the heldout list is a non-empty list of scenario ids, not \(\)"),
        ({"train": ["a", 7], "heldout": ["b"]}, r"the train list is a non-empty list of scenario ids, not \('a', 7\)"),
        ({"train": "a", "heldout": ["b"]}, "the train list is a non-empty list of scenario ids, not 'a'"),
        ({"train": ["a", "c", "a"], "heldout": ["b"]}, r"the train list names \['a'\] more than once"),
        ({"train": ["a"]}, r"a split is a JSON object holding exactly the lists \['train', 'heldout'\]"),
        ({"train": ["a"], "heldout": ["b"], "reserved": ["c"]}, "a split is a JSON object holding exactly the lists"),
        (["a", "b"], "a split is a JSON object holding exactly the lists"),
        ('{"train": ["a"], "heldout": ["b"]', "Expecting ',' delimiter"),
    ],
)
def test_a_split_other_than_two_disjoint_lists_of_the_tables_scenarios_is_refused(tmp_path, document, error):
    path = _write(tmp_path, document)
    with pytest.raises(ValueError, match=error) as refused:
        load_scenario_split(path, TABLE)
    assert str(refused.value).startswith(f"{path}: ")


def test_the_shipped_splits_share_their_train_list_and_hold_out_disjoint_scenarios():
    """The main split holds out only templates that train, the extra-eval split one template that never does; loading
    refuses an id build_scenarios() lacks and a scenario both trained and held out."""
    main = load_scenario_split(SHIPPED_SPLITS / "main.json", SCENARIO_TABLE)
    extra = load_scenario_split(SHIPPED_SPLITS / "extra_eval.json", SCENARIO_TABLE)
    template = {each.scenario_id: each.job for each in SCENARIOS}
    trained = {template[scenario_id] for scenario_id in main.train}
    unseen = {template[scenario_id] for scenario_id in extra.heldout}
    assert extra.train == main.train
    assert {template[scenario_id] for scenario_id in main.heldout} <= trained
    assert len(unseen) == 1 and not unseen & trained, unseen
    assert not set(main.heldout) & set(extra.heldout)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
