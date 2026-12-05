"""Spark recovery training data: the target is escalation where nothing succeeds within the budget, else the least
change among the configurations within 5% of the best expected score; GRPO candidates come in a fixed order with
seeded grid draws, scored by expected score; rows hold role/content messages and come from train scenarios alone, and
the command writes the same ones from the published table when given none."""

import json

import pytest

from scripts.environments.spark_recovery import training_data
from scripts.environments.spark_recovery.items import Item
from scripts.environments.spark_recovery.prompts import build_messages, start_runs
from scripts.environments.spark_recovery.replay_table import ReplayTable, RunRecord, save_replay_table
from scripts.environments.spark_recovery.scenario_split import ScenarioSplit
from scripts.environments.spark_recovery.training_data import (
    build_row_summary,
    build_rows,
    build_training_rows,
    candidate_answers,
    main,
    target_action,
)
from tests.cpu.environments.spark_recovery_hub import patch_table_download
from tests.cpu.environments.spark_recovery_tables import SMALL_SPACE, build_runs, config, scenario

ESCALATE = '{"action": "escalate"}'
# Each answer of SMALL_SPACE by its (memory, partitions).
ANSWER = {
    (memory, partitions): json.dumps(config(memory, partitions))
    for memory in ("512m", "1g", "2g")
    for partitions in ("4", "200")
}


def _failed(scenario_id: str, memory: str, partitions: str, *summaries: str) -> list[RunRecord]:
    return [
        RunRecord(scenario_id, config(memory, partitions), repeat, "failed", 30.0, "SparkException", summary, {})
        for repeat, summary in enumerate(summaries)
    ]


def _failing_but(scenario_id: str, cells) -> list[RunRecord]:
    """``cells`` as given, and one failed run of every other cell."""
    failing = {
        (memory, partitions): [("failed", 5.0)] for memory in ("512m", "1g", "2g") for partitions in ("4", "200")
    }
    return build_runs(scenario_id, {**failing, **cells})


# At 1g, 1g/200 is the best (9.6 s) and 1g/4 within 5% of it (0.96); at 2g, 2g/4 (one of two runs at 8 s) and 1g/200
# (0.833) tie for the best and 1g/4 (0.8) is within 5%. 512m/4's two runs failed alike, so they show one prompt.
A_RUNS = [
    *_failed("a", "512m", "4", "executor lost", "executor lost"),
    *_failed("a", "512m", "200", "out of memory", "result too large"),
    *build_runs("a", {("1g", "4"): [("success", 10.0)] * 2, ("1g", "200"): [("success", 9.6)] * 2}),
    *build_runs("a", {("2g", "4"): [("success", 8.0), ("success", 12.0)]}),
    *_failed("a", "2g", "200", "stage 0 failed", "stage 1 failed"),
]
# 1g/4 scores 9.6 / 10.25 = 0.937 of 1g/200's best: just outside the tolerance.
B_RUNS = _failing_but("b", {("1g", "4"): [("success", 10.25)], ("1g", "200"): [("success", 9.6)]})
TABLE = ReplayTable(
    SMALL_SPACE,
    [scenario("a", job="join"), scenario("b", job="scan"), scenario("c", job="join"), scenario("d", job="scan")],
    [
        *A_RUNS,
        *B_RUNS,
        *_failing_but("c", {("2g", "200"): [("success", 8.0)]}),
        *_failing_but("d", {("2g", "200"): [("success", 8.0)]}),
    ],
)
# d is reserved.
SPLIT = ScenarioSplit(train=("a", "b"), heldout=("c",))


def _target(scenario_id: str, budget: str, memory: str, partitions: str) -> str:
    return SMALL_SPACE.format_action(target_action(TABLE, Item(scenario_id, config(memory, partitions), budget)))


def test_the_target_escalates_where_nothing_within_the_budget_succeeds():
    assert _target("a", "512m", "512m", "4") == ESCALATE
    assert _target("a", "512m", "512m", "200") == ESCALATE
    assert _target("b", "512m", "512m", "4") == ESCALATE


def test_the_target_is_the_least_change_among_the_configurations_near_the_best():
    assert _target("a", "1g", "512m", "4") == ANSWER["1g", "4"], "one change, not the best's two"
    assert _target("a", "1g", "512m", "200") == ANSWER["1g", "200"]
    assert _target("a", "2g", "512m", "4") == ANSWER["1g", "4"], "1g/4 and 2g/4 change one: the first in grid order"
    assert _target("a", "2g", "2g", "200") == ANSWER["1g", "200"], (
        "1g/200 and 2g/4 change one: the first in grid order"
    )
    assert _target("b", "1g", "512m", "4") == ANSWER["1g", "200"], "1g/4 changes one but falls outside the tolerance"


A1 = Item("a", config("512m", "4"), "1g")


def test_candidates_are_the_target_the_escalation_the_start_the_memory_max_then_seeded_grid_draws():
    """At seed 0 the draw keys of A1's repeat-0 row, such as
    ``0|a|1g|{"spark.executor.memory":"512m","spark.sql.shuffle.partitions":"4"}|0|`` and 2g/200's key, have digests
    beginning 078103cf (1g/200), 09e9587a (512m/4), 3f3d487a (2g/200), 8cfeaf03 (2g/4), 98828c8a (512m/200) and
    d4643ba5 (1g/4). The memory-max answer, 1g/4, is the target already."""
    (run,) = [run for run in start_runs(TABLE, A1) if run.repeat == 0]
    order = [ANSWER["1g", "4"], ESCALATE, ANSWER["512m", "4"], ANSWER["1g", "200"], ANSWER["2g", "200"]]
    order += [ANSWER["2g", "4"], ANSWER["512m", "200"]]
    assert candidate_answers(TABLE, A1, run, 7, seed=0) == order
    assert candidate_answers(TABLE, A1, run, 5, seed=0) == order[:5]
    assert candidate_answers(TABLE, A1, run, 2, seed=0) == order[:2]
    assert candidate_answers(TABLE, A1, run, 7, seed=1)[4:] == [
        ANSWER["2g", "4"],
        ANSWER["2g", "200"],
        ANSWER["512m", "200"],
    ]
    with pytest.raises(ValueError, match="the action space holds 7 distinct answers, fewer than 8 candidates"):
        candidate_answers(TABLE, A1, run, 8, seed=0)


def test_a_row_pair_holds_role_and_content_messages_and_scores_each_candidate_by_expected_score():
    run = start_runs(TABLE, A1)[0]
    sft, grpo = build_rows(TABLE, SPLIT, A1, run, 7, seed=0)
    prompt = build_messages(TABLE, A1, run)
    metadata = {"item_id": A1.item_id, "scenario_id": "a", "shown_repeat": 0}
    assert sft == {"messages": [*prompt, {"role": "assistant", "content": ANSWER["1g", "4"]}], **metadata}
    assert grpo == {
        "prompt": prompt,
        "completions": [
            [{"role": "assistant", "content": answer}] for answer in candidate_answers(TABLE, A1, run, 7, 0)
        ],
        "rewards": [0.96, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        **metadata,
    }
    messages = [
        *sft["messages"],
        *grpo["prompt"],
        *(message for completion in grpo["completions"] for message in completion),
    ]
    assert {tuple(message) for message in messages} == {("role", "content")}
    assert json.loads(json.dumps(grpo)) == grpo


def test_an_unfixable_items_escalation_scores_one_and_every_configuration_zero():
    item = Item("a", config("512m", "200"), "512m")
    _, grpo = build_rows(TABLE, SPLIT, item, start_runs(TABLE, item)[1], 4, seed=0)
    assert [completion[0]["content"] for completion in grpo["completions"]][:2] == [ESCALATE, ANSWER["512m", "200"]]
    assert grpo["rewards"] == [1.0, 0.0, 0.0, 0.0]


def test_a_row_whose_candidates_all_score_alike_raises(monkeypatch):
    monkeypatch.setattr(training_data, "expected_score", lambda table, item, action: 0.5)
    with pytest.raises(ValueError, match=r"every candidate answer to item .* scores 0.5: a scoring bug"):
        build_rows(TABLE, SPLIT, A1, start_runs(TABLE, A1)[0], 4, seed=0)


@pytest.mark.parametrize(("scenario_id", "role"), [("c", "holds out"), ("d", "reserves")])
def test_no_row_is_built_for_a_scenario_the_split_does_not_train_on(scenario_id, role):
    item = Item(scenario_id, config("512m", "4"), "2g")
    with pytest.raises(ValueError, match=f"which the split {role}: training rows come from its train scenarios alone"):
        build_rows(TABLE, SPLIT, item, start_runs(TABLE, item)[0], 4, seed=0)


def test_the_rows_cover_each_train_item_and_each_distinct_prompt_of_its_start_cell():
    sft_rows, grpo_rows = build_training_rows(TABLE, SPLIT, 7, seed=0)
    shown = [(row["item_id"], row["shown_repeat"]) for row in sft_rows]
    assert [(row["item_id"], row["shown_repeat"]) for row in grpo_rows] == shown
    assert {row["scenario_id"] for row in sft_rows} == {"a", "b"}
    a_shown = [item_id.split("|")[1:] + [repeat] for item_id, repeat in shown if item_id.startswith("a|")]
    assert [(budget, json.loads(start), repeat) for budget, start, repeat in a_shown] == [
        ("512m", config("512m", "4"), 0),
        ("512m", config("512m", "200"), 0),
        ("512m", config("512m", "200"), 1),
        ("1g", config("512m", "4"), 0),
        ("1g", config("512m", "200"), 0),
        ("1g", config("512m", "200"), 1),
        ("2g", config("512m", "4"), 0),
        ("2g", config("512m", "200"), 0),
        ("2g", config("512m", "200"), 1),
        ("2g", config("2g", "200"), 0),
        ("2g", config("2g", "200"), 1),
    ], "512m/4's two runs failed alike and show one prompt"
    assert len(sft_rows) == 11 + 8
    summary = build_row_summary(TABLE, sft_rows, grpo_rows)
    assert summary["rows"] == 19
    assert summary["rows_per_job"] == {"join": 11, "scan": 8}
    assert summary["escalation_target_share"] == 5 / 19
    assert (summary["reward"]["min"], summary["reward"]["max"]) == (0.0, 1.0)
    assert summary["row_reward_range"]["min"] == 8 / 9.6, "the best expected score of a at 2g"


def test_the_command_writes_both_datasets_once_and_prints_their_summary(tmp_path, capsys):
    table, split, output = tmp_path / "table", tmp_path / "split.json", tmp_path / "data"
    save_replay_table(TABLE, table)
    split.write_text(json.dumps({"train": ["a", "b"], "heldout": ["c"]}), encoding="utf-8")
    argv = ["--table", str(table), "--split", str(split), "--output_dir", str(output), "--candidates", "7"]
    main(argv)
    sft_rows, grpo_rows = build_training_rows(TABLE, SPLIT, 7, seed=0)
    for name, rows in (("sft.jsonl", sft_rows), ("grpo.jsonl", grpo_rows)):
        lines = (output / name).read_text(encoding="utf-8").splitlines()
        assert [json.loads(line) for line in lines] == rows
    assert json.loads(capsys.readouterr().out) == build_row_summary(TABLE, sft_rows, grpo_rows)
    with pytest.raises(SystemExit) as refused:
        main(argv)
    assert refused.value.code == 2 and "exist: write the training data to a directory" in capsys.readouterr().err
    with pytest.raises(SystemExit) as refused:
        main([*argv[:-2], "--candidates", "1"])
    assert refused.value.code == 2 and "a GRPO row compares at least two completions" in capsys.readouterr().err


def test_with_no_table_the_command_writes_the_same_data_from_the_published_one(tmp_path, monkeypatch, capsys):
    """The download serves the snapshot whose table folder the first run names."""
    snapshot, split = tmp_path / "snapshot", tmp_path / "split.json"
    save_replay_table(TABLE, snapshot / "table")
    split.write_text(json.dumps({"train": ["a", "b"], "heldout": ["c"]}), encoding="utf-8")
    download = patch_table_download(monkeypatch, snapshot)
    common = ["--split", str(split), "--candidates", "7"]
    main(["--table", str(snapshot / "table"), *common, "--output_dir", str(tmp_path / "given")])
    given = capsys.readouterr().out
    assert not download.calls
    main([*common, "--output_dir", str(tmp_path / "published")])
    assert capsys.readouterr().out == given
    assert len(download.calls) == 1
    for name in ("sft.jsonl", "grpo.jsonl"):
        assert (tmp_path / "published" / name).read_bytes() == (tmp_path / "given" / name).read_bytes(), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
