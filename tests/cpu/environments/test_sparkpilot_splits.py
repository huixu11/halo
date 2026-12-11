#!/usr/bin/env python
"""SparkPilot splits that hold out whole jobs, faults or memory budgets, the frozen broadcast_join eval rows, and the
overlap report that measures how far eval rows repeat training rows, best fixes within each budget included, on the
packaged replay table and rows."""

import hashlib
import json
from pathlib import Path

import pytest

from halo.environments.tasks.sparkpilot_service import client as service
from scripts.environments.sparkpilot.episode_run import select_rows
from scripts.environments.sparkpilot_splits import holdout_split, overlap
from scripts.environments.sparkpilot_splits.holdout_split import hold_out, parse_rule, read_rows
from tests.common.repo import REPO_ROOT

FROZEN_EVAL = Path(service.EVAL_PATH).with_name("sparkpilot_broadcast_join_heldout.eval.jsonl")
SPARKPILOT_PAGE = REPO_ROOT / "agent-docs/training-methods/async-grpo/environments/tasks/sparkpilot.md"


@pytest.fixture(scope="module")
def table():
    return service.ReplayTable.from_files(service.REPLAY_PATHS, service.PLANS_PATH, service.SKEW_PATH)


@pytest.fixture(scope="module")
def packaged():
    return read_rows(service.TRAIN_PATH), read_rows(service.EVAL_PATH)


def test_a_held_job_leaves_training_and_joins_the_eval_rows(packaged):
    train, held_eval = packaged
    new_train, new_eval = hold_out(train, held_eval, [("job", "broadcast_join")])
    assert all(row["job"] != "broadcast_join" for row in new_train)
    assert new_eval[: len(held_eval)] == held_eval
    assert len(new_train) + len(new_eval) == len(train) + len(held_eval)
    moved = {row["spark_job_id"] for row in new_eval[len(held_eval) :]}
    assert moved == {row["spark_job_id"] for row in train if row["job"] == "broadcast_join"}


def test_a_held_fault_leaves_the_other_rows_of_its_job_in_training(packaged):
    train, held_eval = packaged
    new_train, _ = hold_out(train, held_eval, [("fault", "lose_shuffle_files")])
    assert all(row["fault"] != "lose_shuffle_files" for row in new_train)
    assert {row["job"] for row in new_train} == {row["job"] for row in train}


@pytest.mark.parametrize("text", ["job", "job=", "start_cell_id=abc", "=agg_skew"])
def test_a_rule_names_a_holdable_field_and_a_value(text):
    with pytest.raises(ValueError, match="a hold rule is"):
        parse_rule(text)


def test_a_rule_no_row_matches_and_a_row_in_both_splits_are_refused(packaged):
    train, held_eval = packaged
    with pytest.raises(ValueError, match="no row has job = 'word_count'"):
        hold_out(train, held_eval, [("job", "word_count")])
    with pytest.raises(ValueError, match="in both the training and the eval rows"):
        hold_out([*train, held_eval[0]], held_eval, [("job", "agg_skew")])


def test_the_frozen_eval_rows_are_the_held_out_failed_starts_a_served_run_plays_and_the_page_names_their_hash(
    packaged, tmp_path
):
    """The broadcast_join hold-out's failed starts with no injected fault, in the split's order and as the split writes
    them, each of which a served run of the file plays: a change to the packaged rows, to the split or to the rows a
    run selects fails here, as does a hash the SparkPilot page no longer names."""
    _, held_eval = hold_out(*packaged, [("job", "broadcast_join")])
    held = ("broadcast_join", "failure", "none")
    played = [row for row in held_eval if (row["job"], row["task"], row["fault"]) == held]
    assert len(played) == 324
    written = tmp_path / "frozen.jsonl"
    holdout_split.write_rows(str(written), played)
    assert FROZEN_EVAL.read_bytes() == written.read_bytes()
    assert select_rows(played, len(played)) == played
    assert hashlib.sha256(FROZEN_EVAL.read_bytes()).hexdigest() in SPARKPILOT_PAGE.read_text(encoding="utf-8")


def test_the_split_is_written_beside_the_packaged_file_names(tmp_path, capsys):
    out_dir = tmp_path / "held"
    holdout_split.main(["--hold", "job=collect_big", "--out_dir", str(out_dir)])
    printed = json.loads(capsys.readouterr().out)
    train = read_rows(str(out_dir / holdout_split.TRAIN_NAME))
    held_eval = read_rows(str(out_dir / holdout_split.EVAL_NAME))
    assert (printed["train_rows"], printed["eval_rows"]) == (len(train), len(held_eval))
    assert "collect_big" not in {row["job"] for row in train}
    with pytest.raises(FileExistsError):
        holdout_split.main(["--hold", "job=collect_big", "--out_dir", str(out_dir)])


def test_masked_numbers_leave_texts_that_differ_in_numbers_alone_equal():
    first = "FAILED after 39.553s\n  Executors: 5 added, 4 removed"
    second = "FAILED after 41.2s\n  Executors: 3 added, 2 removed"
    assert first != second
    assert overlap.mask_numbers(first) == overlap.mask_numbers(second)
    assert overlap.mask_numbers(first) != overlap.mask_numbers("TIMED OUT after 300s")


def test_nearest_similarity_is_the_best_jaccard_over_the_pool():
    words = " ".join(f"w{i}" for i in range(12))
    same = overlap.word_ngrams(words)
    shifted = overlap.word_ngrams(words.replace("w11", "x"))
    assert overlap.nearest_similarity(same, [shifted, same]) == 1.0
    assert 0 < overlap.nearest_similarity(same, [shifted]) < 1
    assert overlap.nearest_similarity(same, []) == 0.0


def test_the_packaged_eval_rows_open_on_training_observations_but_for_numbers(table, packaged):
    report = overlap.overlap_report(table, *packaged)
    every = report["groups"]["all"]
    assert every["rows"] == len(packaged[1])
    assert every["observation_in_training"] == 0.0
    assert every["observation_in_training_but_numbers"] > 0.5
    assert "None" not in every["start_config_distance"]
    assert {"memory_budget:512m", "memory_budget:1g", "memory_budget:2g"} <= set(report["groups"])


def test_a_held_job_shares_no_start_or_observation_with_training(table, packaged):
    new_train, new_eval = hold_out(*packaged, [("job", "broadcast_join")])
    held = overlap.overlap_report(table, new_train, new_eval)["groups"]["job:broadcast_join"]
    assert held["observation_in_training_but_numbers"] == 0.0
    assert held["start_config_distance"] == {"None": held["rows"]}


def test_the_best_fix_stays_within_the_budget(table):
    assert table.find_best_cell("agg_skew", "512m") is None
    rewrite, cell = table.find_best_cell("agg_skew", "1g")
    assert table.by_cell[("agg_skew", rewrite, cell)][0]["config"][service.MEMORY_KEY] == "1g"
    assert table.find_best_cell("agg_skew", "2g") != (rewrite, cell)


def test_a_held_budget_keeps_the_best_fixes_another_budget_shares(table, packaged):
    train, held_eval = packaged
    new_train, new_eval = hold_out(train, held_eval, [parse_rule("memory_budget=1g")])
    assert all(row["memory_budget"] != "1g" for row in new_train)
    groups = overlap.overlap_report(table, new_train, new_eval[len(held_eval) :])["groups"]
    assert groups["job:collect_big"]["best_fix_in_training"] == 1.0
    assert groups["job:broadcast_join"]["best_fix_in_training"] == 1.0
    assert groups["job:agg_skew"]["best_fix_in_training"] == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
