"""The Spark recovery eval: disjoint draws of the held-out pool ordered by the sha256 of the item id, a loop that asks a
model every item with bounded concurrency and stops on a failed request, answers scored into per-item records and
summaries overall and per job, the boundary that keeps every module but the eval commands free of halo, and the
snake_case spelling of every flag the folder's modules declare."""

import asyncio
import json
from dataclasses import asdict

import pytest

from scripts.environments.spark_recovery.action_space import ACTION_SPACE, Escalate, Reconfigure
from scripts.environments.spark_recovery.evaluation import (
    MAX_ANSWER_TOKENS,
    answer_items,
    ask_concurrently,
    build_report,
    heldout_draw,
    save_records,
    score_answers,
)
from scripts.environments.spark_recovery.items import Item, build_items
from scripts.environments.spark_recovery.prompts import build_messages, shown_run
from scripts.environments.spark_recovery.replay_table import ReplayTable, RunRecord
from scripts.environments.spark_recovery.scenario_split import ScenarioSplit
from scripts.environments.spark_recovery.scoring import Summary
from tests.cpu.environments.spark_recovery_sources import SPARK_RECOVERY, declared_flags, imported_modules
from tests.cpu.environments.spark_recovery_tables import SMALL_SPACE, config, scenario

EVAL_COMMANDS = {SPARK_RECOVERY / "evaluate.py", SPARK_RECOVERY / "evaluate_general_ability.py"}
ESCALATE = '{"action": "escalate"}'


def _runs(scenario_id: str, successes: dict[tuple[str, str], float]) -> list[RunRecord]:
    """One successful run of each cell ``successes`` maps to its seconds; two failed runs of every other cell, each
    with an error of its own, so the run a prompt shows can be told apart."""
    runs = []
    for memory in ("512m", "1g", "2g"):
        for partitions in ("4", "200"):
            cell = config(memory, partitions)
            if (memory, partitions) in successes:
                runs.append(RunRecord(scenario_id, cell, 0, "success", successes[memory, partitions], None, None, {}))
            else:
                runs += [
                    RunRecord(
                        scenario_id, cell, repeat, "failed", 30.0, "SparkException", f"stage {repeat} failed", {}
                    )
                    for repeat in (0, 1)
                ]
    return runs


# a trains; b's 11 items and c's 7 are the held-out pool.
TABLE = ReplayTable(
    SMALL_SPACE,
    [scenario("a", job="join"), scenario("b", job="scan"), scenario("c", job="join")],
    [
        *_runs("a", {("1g", "200"): 12.0}),
        *_runs("b", {("2g", "200"): 8.0}),
        *_runs("c", {("512m", "200"): 20.0, ("1g", "200"): 10.0}),
    ],
)
SPLIT = ScenarioSplit(train=("a",), heldout=("b", "c"))


def _cells(items: list[Item]) -> list[tuple[str, str, str, str]]:
    return [(item.scenario_id, item.budget, *item.start_config.values()) for item in items]


def test_the_heldout_pool_is_cut_into_disjoint_draws():
    pool = build_items(TABLE, scenario_ids=SPLIT.heldout)
    assert len(pool) == 18
    draws = [heldout_draw(TABLE, SPLIT, 5, draw) for draw in range(3)]
    ids = [item.item_id for draw in draws for item in draw]
    assert len(ids) == len(set(ids)) == 15, "no two draws share an item"
    assert {item.scenario_id for draw in draws for item in draw} == {"b", "c"}, "no train item"
    assert [item for draw in draws for item in draw] == heldout_draw(TABLE, SPLIT, 15, 0), "one order, cut in turn"
    reordered = ScenarioSplit(train=("a",), heldout=("c", "b"))
    assert heldout_draw(TABLE, reordered, 5, 2) == draws[2], "the order depends on the item ids alone"


def test_a_draw_takes_the_items_next_in_the_order_of_their_ids_sha256():
    """The 18 held-out ids, such as ``c|1g|{"spark.executor.memory":"512m","spark.sql.shuffle.partitions":"4"}``,
    have digests beginning 2dcd84c3, 39654062, 5203130d and 60294ef8 (draw 0 of 4 items), then 6615b8db (c, 2g, start
    2g/4), 66688b7f (c, 512m, 512m/4), 749d712a (b, 2g, 1g/4) and 80b92bae (b, 512m, 512m/4)."""
    assert _cells(heldout_draw(TABLE, SPLIT, 4, 1)) == [
        ("c", "2g", "2g", "4"),
        ("c", "512m", "512m", "4"),
        ("b", "2g", "1g", "4"),
        ("b", "512m", "512m", "4"),
    ]


def test_a_draw_the_pool_does_not_hold_raises_with_the_pool_size():
    assert len(heldout_draw(TABLE, SPLIT, 6, 2)) == 6
    with pytest.raises(ValueError, match="the held-out pool holds 18 items, and draw 3 of 5 items needs 20"):
        heldout_draw(TABLE, SPLIT, 5, 3)
    with pytest.raises(ValueError, match="the held-out pool holds 18 items, and draw 0 of 19 items needs 19"):
        heldout_draw(TABLE, SPLIT, 19, 0)
    for count, draw in ((0, 0), (3, -1)):
        with pytest.raises(ValueError, match="a draw holds at least one item and draws are numbered from 0"):
            heldout_draw(TABLE, SPLIT, count, draw)


BOTH_BEST = '{"spark.executor.memory": "2g", "spark.sql.shuffle.partitions": "200"}'
SCORED = [
    (Item("b", config("512m", "4"), "512m"), ESCALATE, "scan", "escalated", 1.0, False),
    (Item("b", config("512m", "4"), "2g"), BOTH_BEST, "scan", "fixed", 1.0, True),
    (Item("c", config("512m", "4"), "1g"), BOTH_BEST, "join", "over_budget", 0.0, True),
    (Item("c", config("512m", "4"), "512m"), "Raise the executor memory.", "join", "invalid", 0.0, True),
    (Item("b", config("1g", "4"), "1g"), "", "scan", "invalid", 0.0, False),
]


def test_answers_are_scored_into_records_and_summaries_overall_and_per_job():
    items, answers = [row[0] for row in SCORED], [row[1] for row in SCORED]
    evaluation = score_answers(TABLE, items, answers, seed=0)
    assert [tuple(asdict(record).values()) for record in evaluation.records] == [
        (item.item_id, item.scenario_id, job, item.budget, answer, outcome, score, fixable)
        for item, answer, job, outcome, score, fixable in SCORED
    ]
    assert evaluation.overall == Summary(5, 3, 0.4, 1 / 3, 0.4, 0.2, 1, 0, 1, 0)
    assert list(evaluation.per_job) == ["join", "scan"]
    assert evaluation.per_job["join"] == Summary(2, 2, 0.0, 0.0, 0.5, 0.5, 0, 0, 0, 0)
    assert evaluation.per_job["scan"] == Summary(3, 1, 2 / 3, 1.0, 1 / 3, 0.0, 1, 0, 1, 0)
    with pytest.raises(ValueError, match="zip"):
        score_answers(TABLE, items, answers[:-1], seed=0)
    with pytest.raises(ValueError, match="no scores to summarize"):
        score_answers(TABLE, [], [], seed=0)


def test_the_loop_asks_each_items_prompt_with_bounded_concurrency_and_keeps_item_order():
    items = heldout_draw(TABLE, SPLIT, 18, 0)
    pending, peak, asked = 0, 0, []

    async def reply(messages):
        nonlocal pending, peak
        pending += 1
        peak = max(peak, pending)
        asked.append(messages)
        # The earlier a prompt is asked, the later its reply comes.
        await asyncio.sleep(0.002 * (len(items) - len(asked)))
        pending -= 1
        return messages[1]["content"]

    answers = asyncio.run(answer_items(TABLE, items, 3, reply, max_workers=4))
    prompts = [build_messages(TABLE, item, shown_run(TABLE, item, 3)) for item in items]
    assert answers == [prompt[1]["content"] for prompt in prompts]
    assert sorted(map(json.dumps, asked)) == sorted(map(json.dumps, prompts))
    assert peak == 4
    other_seed = [build_messages(TABLE, item, shown_run(TABLE, item, 4)) for item in items]
    assert other_seed != prompts, "the seed picks the run each prompt shows"
    with pytest.raises(ValueError, match="answering takes at least one worker, not 0"):
        asyncio.run(answer_items(TABLE, items, 3, reply, max_workers=0))
    assert len(asked) == len(items), "a refused loop asks nothing"


def test_any_request_is_asked_with_bounded_concurrency_and_answered_in_request_order():
    """What the asker returns comes back as it is, None included, in the order of the requests."""
    pending, peak, asked = 0, 0, []

    async def ask(request):
        nonlocal pending, peak
        pending += 1
        peak = max(peak, pending)
        asked.append(request)
        # The earlier a request is asked, the later its answer comes.
        await asyncio.sleep(0.002 * (10 - request))
        pending -= 1
        return None if request % 3 == 0 else f"answer {request}"

    answers = asyncio.run(ask_concurrently(list(range(10)), ask, max_workers=3))
    assert answers == [None if request % 3 == 0 else f"answer {request}" for request in range(10)]
    assert sorted(asked) == list(range(10))
    assert peak == 3


def test_a_reply_with_no_text_is_an_empty_answer():
    items = heldout_draw(TABLE, SPLIT, 6, 0)

    async def reply(messages):
        return None

    answers = asyncio.run(answer_items(TABLE, items, 0, reply))
    assert answers == [""] * 6
    assert {record.outcome for record in score_answers(TABLE, items, answers, seed=0).records} == {"invalid"}


def test_a_failed_request_stops_the_loop_with_its_error_and_is_never_scored():
    items = heldout_draw(TABLE, SPLIT, 18, 0)
    asked, cancelled = [], []

    async def reply(messages):
        asked.append(messages)
        if len(asked) == 4:
            raise ConnectionError("the endpoint went away")
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.append(messages)
            raise
        return "unreachable"

    with pytest.raises(ExceptionGroup) as stopped:
        asyncio.run(answer_items(TABLE, items, 0, reply, max_workers=4))
    assert [repr(error) for error in stopped.value.exceptions] == ["ConnectionError('the endpoint went away')"]
    assert len(cancelled) == len(asked) - 1, "every other reply asked is cancelled, none answered"
    assert len(asked) < len(items), "the loop stops instead of asking the remaining items"


def test_the_report_names_the_run_its_sampling_and_its_summaries():
    evaluation = score_answers(TABLE, [row[0] for row in SCORED], [row[1] for row in SCORED], seed=0)
    report = build_report("served-model", 3, 1, evaluation)
    assert report == {
        "model": "served-model",
        "seed": 3,
        "items": 5,
        "draw": 1,
        "sampling": {"temperature": 0.0, "max_tokens": MAX_ANSWER_TOKENS},
        "overall": asdict(evaluation.overall),
        "per_job": {"join": asdict(evaluation.per_job["join"]), "scan": asdict(evaluation.per_job["scan"])},
    }
    assert json.loads(json.dumps(report)) == report


def test_records_are_saved_as_json_lines_to_a_new_file(tmp_path):
    evaluation = score_answers(TABLE, [row[0] for row in SCORED], [row[1] for row in SCORED], seed=0)
    path = tmp_path / "eval" / "records.jsonl"
    save_records(evaluation.records, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [asdict(record) for record in evaluation.records]
    with pytest.raises(FileExistsError):
        save_records(evaluation.records, path)


def test_the_answer_budget_holds_the_longest_answer_twice_over():
    """Byte-level BPE gives an ASCII text at most one token per character."""
    answers = [
        ACTION_SPACE.format_action(Reconfigure(configuration)) for configuration in ACTION_SPACE.configurations()
    ]
    assert 2 * max(len(answer) for answer in [*answers, ACTION_SPACE.format_action(Escalate())]) <= MAX_ANSWER_TOKENS


def test_only_the_eval_commands_import_halo_or_the_shared_cli_arguments():
    for path in sorted(SPARK_RECOVERY.glob("*.py")):
        halo = sorted(
            module
            for module in imported_modules(path)
            if module.split(".")[0] == "halo" or module.split(".")[:2] == ["scripts", "cli_arguments"]
        )
        assert bool(halo) == (path in EVAL_COMMANDS), f"{path.name} imports {halo}"
    assert all(path.is_file() for path in EVAL_COMMANDS)


def test_every_flag_a_module_of_the_folder_declares_is_snake_case():
    """One spelling across the folder's commands, the one the shared CLI arguments use."""
    declared = {path.name: declared_flags(path) for path in sorted(SPARK_RECOVERY.glob("*.py"))}
    hyphenated = [f"{name} {flag}" for name, flags in declared.items() for flag in sorted(flags) if "-" in flag[2:]]
    assert not hyphenated, f"spell each flag in snake_case: {hyphenated}"
    assert {"--output_dir", "--action_space"} <= declared["recorder.py"], "the reader misses the recorder's flags"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
