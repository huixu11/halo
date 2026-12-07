#!/usr/bin/env python
"""The SparkPilot report card on episodes played through the real environment and its packaged replay table."""

import asyncio
import dataclasses
import json

import pytest

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY
from halo.environments.registry import build_environment
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY, serialize_trajectory, write_trajectories_jsonl
from halo.environments.tasks.sparkpilot_service import client as service
from halo.environments.tools.accounting import tool_call_outcome
from halo.rewards.terms import OBJECTIVE_TERM_NAME, component_key
from scripts.environments.sparkpilot_eval import evaluate, metrics
from scripts.environments.sparkpilot_eval.episode_outcomes import (
    TOOL_ERROR_PREFIX,
    EpisodeOutcome,
    executor_resource,
    read_episodes,
    replay_episodes,
    smallest_executor_resource,
)
from scripts.environments.sparkpilot_eval.reference_policies import (
    REFERENCE_POLICIES,
    best_known_cell,
    play_reference_policy,
)

COLLECT_BIG = "collect_big|00ce3bef61|r0"  # fails: driver.maxResultSize too small
OBJECTIVE = component_key(OBJECTIVE_TERM_NAME)
RAISE_RESULT_SIZE = ("set_config", {"key": "spark.driver.maxResultSize", "value": "1g"})


@pytest.fixture(scope="module")
def table():
    return service.ReplayTable.from_files(service.REPLAY_PATHS, service.PLANS_PATH, service.SKEW_PATH)


@pytest.fixture(scope="module")
def eval_rows():
    with open(service.EVAL_PATH) as f:
        return [json.loads(line) for line in f]


def _play(turns, final_text="Fixed.", job_id=COLLECT_BIG):
    """One episode on the built-in environment: each turn is a list of (tool, arguments); returns its eval record."""

    async def run():
        env = build_environment("sparkpilot", {})
        try:
            ids, _ = await env.reset_async(["Fix the job"], [{"spark_job_id": job_id}])
            number = 0
            for turn in turns:
                calls = []
                for name, arguments in turn:
                    number += 1
                    function = {"name": name, "arguments": json.dumps(arguments)}
                    calls.append({"id": f"call-{number}", "type": "function", "function": function})
                await env.step_async(ids, [""], [{"tool_calls": calls}])
            if final_text is not None:
                await env.step_async(ids, [final_text], [{}])
            trajectory = env.get_trajectories(ids)[0]
            sample = {"reward": trajectory.total_reward, "success": None, "stats": {}}
            return {
                "id": job_id,
                "group": None,
                "samples": [{**sample, "trajectory": serialize_trajectory(trajectory)}],
            }
        finally:
            env.close()
            await asyncio.sleep(0)

    return asyncio.run(run())


def _episodes(tmp_path, records):
    path = str(tmp_path / "trajectories.jsonl")
    write_trajectories_jsonl(path, {"env_type": "sparkpilot"}, records)
    return read_episodes(path)


def _outcome(**changes):
    base = EpisodeOutcome(
        spark_job_id="job|cell|r0",
        job="agg_skew",
        start_fault="none",
        completed=True,
        final_status="success",
        final_correct=True,
        final_job_wall_s=10.0,
        best_job_wall_s=5.0,
        reruns=2,
        config_changes=1,
        rewrite_changes=0,
        resource=2.0,
        tool_calls=4,
        successful_tool_calls=3,
        score=0.75,
    )
    return dataclasses.replace(base, **changes)


def test_tool_error_prefix_is_the_one_halo_writes():
    env = build_environment("sparkpilot", {})
    try:
        assert tool_call_outcome("rerun", ValueError("refused"))[0].startswith(TOOL_ERROR_PREFIX)
        assert env.registry.unknown_tool_message("no_such_tool").startswith(TOOL_ERROR_PREFIX)
    finally:
        env.close()


def test_replayed_episode_scores_what_the_run_paid(tmp_path, table):
    record = _play(
        [
            [("get_summary", {})],
            [("set_config", {"key": "spark.driver.maxResultSize", "value": "9g"})],  # not a grid value
            [("apply_rewrite", {"rewrite": "salt_keys"})],  # another job's rewrite
            [("no_such_tool", {})],
            [RAISE_RESULT_SIZE, ("rerun", {})],
        ]
    )
    episodes = _episodes(tmp_path, [record])
    outcomes, left_out = replay_episodes(episodes, table)

    (outcome,) = outcomes
    assert left_out == {"generation_errors": 0, "invalid": 0}
    assert metrics.ending(outcome) == metrics.FIXED
    assert (outcome.reruns, outcome.config_changes, outcome.rewrite_changes) == (1, 1, 0)
    assert (outcome.tool_calls, outcome.successful_tool_calls) == (6, 3)
    assert outcome.resource == executor_resource(table.by_record[COLLECT_BIG]["config"])
    assert outcome.score == pytest.approx(episodes[0]["info"][REWARD_COMPONENTS_KEY][OBJECTIVE])
    assert outcome.score > 0.5


def test_trap_rewrite_is_a_wrong_result_and_scores_nothing(tmp_path, table):
    record = _play([[("apply_rewrite", {"rewrite": "sample_rows"}), ("rerun", {})]])
    (outcome,), _ = replay_episodes(_episodes(tmp_path, [record]), table)

    assert outcome.final_status == "success" and not outcome.final_correct
    assert metrics.ending(outcome) == metrics.WRONG_RESULT
    assert outcome.score == 0.0 and metrics.composite_score(outcome) == 0.0


def test_fixed_job_without_a_final_answer_is_unfinished(tmp_path, table):
    record = _play([[RAISE_RESULT_SIZE, ("rerun", {})]], final_text=None)
    (outcome,), _ = replay_episodes(_episodes(tmp_path, [record]), table)

    assert outcome.final_correct and not outcome.completed
    assert metrics.ending(outcome) == metrics.UNFINISHED
    assert outcome.score == 0.0


def test_episode_with_no_rerun_is_not_fixed(tmp_path, table):
    record = _play([[("get_summary", {})]])
    (outcome,), _ = replay_episodes(_episodes(tmp_path, [record]), table)

    assert metrics.ending(outcome) == metrics.NOT_FIXED
    assert outcome.resource is None and outcome.reruns == 0


def test_replay_refuses_a_score_the_run_did_not_pay(tmp_path, table):
    (episode,) = _episodes(tmp_path, [_play([[RAISE_RESULT_SIZE, ("rerun", {})]])])
    episode["info"][REWARD_COMPONENTS_KEY][OBJECTIVE] += 0.1

    with pytest.raises(ValueError, match="replay_seed"):
        replay_episodes([episode], table)


def test_lost_episodes_are_counted_and_not_scored(tmp_path, table):
    (episode,) = _episodes(tmp_path, [_play([[RAISE_RESULT_SIZE, ("rerun", {})]])])
    lost = {"type": "episode", "id": COLLECT_BIG, GENERATION_ERROR_KEY: "engine timeout"}

    outcomes, left_out = replay_episodes([episode, lost], table)
    assert len(outcomes) == 1
    assert left_out == {"generation_errors": 1, "invalid": 0}


def test_composite_score_weighs_the_four_parts():
    assert sum(metrics.COMPOSITE_WEIGHTS.values()) == pytest.approx(1.0)
    outcome = _outcome()
    assert metrics.speed_ratio(outcome) == 0.5
    assert metrics.tool_call_accuracy(outcome) == 0.75
    assert metrics.efficiency(outcome) == pytest.approx(0.5 * smallest_executor_resource() / 2.0 + 0.5 / 2)
    expected = 0.45 + 0.30 * 0.5 + 0.15 * metrics.efficiency(outcome) + 0.10 * 0.75
    assert metrics.composite_score(outcome) == pytest.approx(expected)
    assert metrics.composite_score(_outcome(completed=False)) == 0.0


def test_report_card_rates_and_groups():
    episodes = [
        _outcome(),
        _outcome(final_job_wall_s=5.0, score=1.0, job="collect_big"),
        _outcome(final_correct=False, score=0.0, start_fault="kill_executors"),
        _outcome(final_status="failure", final_correct=False, score=0.0),
    ]
    card = metrics.report_card(episodes)

    assert set(card) == {"all", "job:agg_skew", "job:collect_big", "start:config", "start:fault"}
    everything = card["all"]
    assert sum(everything[f"{name}_rate"] for name in metrics.ENDINGS) == pytest.approx(1.0)
    assert everything["fixed_rate"] == 0.5 and everything["wrong_result_rate"] == 0.25
    assert everything["speed_ratio"] == 0.75  # over the two fixed episodes only
    assert everything["training_score"] == pytest.approx((0.75 + 1.0) / 4)
    low, high = everything["fixed_rate_interval"]
    assert low <= 0.5 <= high
    assert metrics.report_card(episodes)["all"] == everything  # the bootstrap is seeded
    assert card["start:fault"]["speed_ratio"] is None and card["start:fault"]["speed_ratio_interval"] is None
    assert "| policy | group |" in metrics.format_report({"model": card})


def test_best_known_cell_is_the_tables_best_time(table):
    for job, best in table.best_job_wall_s.items():
        rewrite, config = best_known_cell(table, job)
        runs = [r["job_wall_s"] for r in table.by_cell[(job, rewrite, service.cell_id(config))]]
        assert sorted(runs)[len(runs) // 2] == best


def test_reference_policies_bound_the_report_card(table, eval_rows):
    cards = {
        name: metrics.report_card(play_reference_policy(policy, eval_rows, table))
        for name, policy in REFERENCE_POLICIES.items()
    }
    ceiling, floor = cards["best_known"]["all"], cards["rerun_only"]["all"]

    assert ceiling["n"] == floor["n"] == len(eval_rows)
    assert ceiling["fixed_rate"] == 1.0
    assert ceiling["speed_ratio"] > 0.99 and ceiling["training_score"] > 0.99
    # A transient fault is fixed by a plain rerun; a config that fails does not start working by itself.
    assert cards["rerun_only"]["start:fault"]["fixed_rate"] == 1.0
    assert cards["rerun_only"]["start:config"]["fixed_rate"] < 0.05
    assert floor["training_score"] < 0.2 < ceiling["composite_score"]


def test_evaluate_writes_the_cards_and_every_episode(tmp_path, capsys):
    trajectories = tmp_path / "trajectories.jsonl"
    write_trajectories_jsonl(str(trajectories), {}, [_play([[RAISE_RESULT_SIZE, ("rerun", {})]])])
    output = tmp_path / "report.json"

    evaluate.main(["--trajectories", f"model={trajectories}", "--output_path", str(output)])

    assert "| model | all | 1 |" in capsys.readouterr().out
    dump = json.loads(output.read_text())
    assert dump["cards"]["model"]["all"]["fixed_rate"] == 1.0
    assert dump["episodes"]["model"][0]["spark_job_id"] == COLLECT_BIG


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
