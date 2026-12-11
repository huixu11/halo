#!/usr/bin/env python
"""The SparkPilot report card on episodes played through the real environment and its packaged replay table."""

import asyncio
import dataclasses
import json
import statistics

import pytest

from halo.environments.episodes.episode_keys import REWARD_COMPONENTS_KEY
from halo.environments.registry import build_environment
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY, serialize_trajectory, write_trajectories_jsonl
from halo.environments.tasks.sparkpilot_service import client as service
from halo.environments.tasks.sparkpilot_service.evaluate import SLOW_FIXED_FACTOR
from halo.environments.tools.accounting import tool_call_outcome
from halo.rewards.terms import OBJECTIVE_TERM_NAME, component_key
from scripts.environments.sparkpilot_eval import evaluate, metrics
from scripts.environments.sparkpilot_eval.episode_outcomes import (
    TOOL_ERROR_PREFIX,
    EpisodeOutcome,
    executor_resource,
    outcome_of_record,
    read_episode_records,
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
# Lines `sparkpilot_service/evaluate.py --out` wrote for a scripted policy on the packaged table: COLLECT_BIG fixed
# by RAISE_RESULT_SIZE and one rerun, its sibling start r1 after the `sample_rows` trap, and an episode the policy
# server lost.
_RECORD_CONFIG = {
    "spark.executor.memory": "1g",
    "spark.sql.shuffle.partitions": "200",
    "spark.sql.adaptive.enabled": "false",
    "spark.sql.autoBroadcastJoinThreshold": "10m",
    "spark.driver.maxResultSize": "1g",
    "spark.executor.cores": "2",
}
RECORD_FIXED = {
    "spark_job_id": COLLECT_BIG,
    "job": "collect_big",
    "fault": "none",
    "sample": 0,
    "completed": True,
    "truncated": False,
    "invalid": False,
    "turns": 3,
    "tool_calls": 2,
    "reward": 0.7869955156950673,
    "final_status": "success",
    "final_correct": True,
    "final_job_wall_s": 7.805,
    "best_job_wall_s": 2.919,
    "start_job_wall_s": 3.403,
    "final_config": _RECORD_CONFIG,
    "final_rewrite": "none",
    "reruns": 1,
    "config_changes": 1,
    "rewrite_changes": 0,
    "spark_seconds": 14.465,
    "score": 0.6869955156950673,
}
RECORD_TRAP = {
    **RECORD_FIXED,
    "spark_job_id": "collect_big|00ce3bef61|r1",
    "reward": 0.1,
    "final_correct": False,
    "final_job_wall_s": 3.738,
    "start_job_wall_s": 3.431,
    "final_config": {**_RECORD_CONFIG, "spark.driver.maxResultSize": "64m"},
    "final_rewrite": "sample_rows",
    "config_changes": 0,
    "rewrite_changes": 1,
    "spark_seconds": 10.986,
    "score": 0.0,
}
RECORD_LOST = {
    "spark_job_id": "collect_big|00ce3bef61|r2",
    "job": "collect_big",
    "fault": "none",
    "sample": 0,
    "error": "ConnectionError: policy server down",
}


@pytest.fixture(scope="module")
def table():
    return service.ReplayTable.from_files(service.REPLAY_PATHS, service.PLANS_PATH, service.SKEW_PATH)


@pytest.fixture(scope="module")
def eval_rows():
    with open(service.EVAL_PATH) as f:
        return [json.loads(line) for line in f]


def _play(turns, final_text="Fixed.", job_id=COLLECT_BIG, max_turns=None):
    """One episode on the built-in environment: each turn is a list of (tool, arguments); returns its eval record.
    With ``max_turns`` the environment ends the episode itself once that many turns are played."""

    async def run():
        env = build_environment("sparkpilot", {} if max_turns is None else {"max_turns": max_turns})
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


def test_a_value_sent_as_text_replays_as_the_run_took_it(tmp_path, table):
    """vLLM's qwen3_coder parser sends ``value`` as text: the run sets it, and the replay takes the recorded call."""
    partitions = ("set_config", {"key": "spark.sql.shuffle.partitions", "value": "32"})
    episodes = _episodes(tmp_path, [_play([[partitions, RAISE_RESULT_SIZE, ("rerun", {})]])])
    (outcome,), _ = replay_episodes(episodes, table)  # raises unless it replays to the score the run paid

    assert (outcome.config_changes, outcome.tool_calls, outcome.successful_tool_calls) == (2, 3, 3)


def test_trap_rewrite_is_a_wrong_result_and_scores_nothing(tmp_path, table):
    record = _play([[("apply_rewrite", {"rewrite": "sample_rows"}), ("rerun", {})]])
    (outcome,), _ = replay_episodes(_episodes(tmp_path, [record]), table)

    assert outcome.final_status == "success" and not outcome.final_correct
    assert metrics.ending(outcome) == metrics.WRONG_RESULT
    assert outcome.score == 0.0 and metrics.composite_score(outcome) == 0.0


def test_fixed_job_without_a_final_answer_is_unfinished(tmp_path, table):
    record = _play([[RAISE_RESULT_SIZE, ("rerun", {})]], final_text=None, max_turns=1)
    (episode,) = _episodes(tmp_path, [record])
    (outcome,), _ = replay_episodes([episode], table)

    assert episode["info"][REWARD_COMPONENTS_KEY][OBJECTIVE] == 0.0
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


def test_replay_refuses_an_episode_with_no_objective_to_check(tmp_path, table):
    (episode,) = _episodes(tmp_path, [_play([[RAISE_RESULT_SIZE, ("rerun", {})]])])
    del episode["info"][REWARD_COMPONENTS_KEY][OBJECTIVE]

    with pytest.raises(ValueError, match="records no objective"):
        replay_episodes([episode], table)


def test_replay_closes_its_client_when_an_episode_is_refused(tmp_path, table, monkeypatch):
    (episode,) = _episodes(tmp_path, [_play([[RAISE_RESULT_SIZE, ("rerun", {})]])])
    closed = []
    aclose = service.ReplaySparkToolsClient.aclose

    async def recording_aclose(self):
        closed.append(self)
        await aclose(self)

    monkeypatch.setattr(service.ReplaySparkToolsClient, "aclose", recording_aclose)

    with pytest.raises(ValueError, match="no info"):
        replay_episodes([episode, {"type": "episode", "id": COLLECT_BIG, "messages": []}], table)
    assert len(closed) == 1


def test_lost_episodes_are_counted_and_not_scored(tmp_path, table):
    (episode,) = _episodes(tmp_path, [_play([[RAISE_RESULT_SIZE, ("rerun", {})]])])
    lost = {"type": "episode", "id": COLLECT_BIG, GENERATION_ERROR_KEY: "engine timeout"}

    outcomes, left_out = replay_episodes([episode, lost], table)
    assert len(outcomes) == 1
    assert left_out == {"generation_errors": 1, "invalid": 0}


def test_episode_record_gives_the_outcome_its_trajectory_replays_to(tmp_path, table):
    (replayed,), _ = replay_episodes(_episodes(tmp_path, [_play([[RAISE_RESULT_SIZE, ("rerun", {})]])]), table)

    assert outcome_of_record(RECORD_FIXED) == dataclasses.replace(replayed, successful_tool_calls=None)


def test_episode_records_fill_the_card_but_for_tool_accuracy(tmp_path):
    path = tmp_path / "records.jsonl"
    invalid = {**RECORD_LOST, "invalid": True, "error": "SparkInfraError: no session"}
    records = [RECORD_LOST, RECORD_FIXED, RECORD_TRAP, invalid]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))

    outcomes, left_out = read_episode_records(str(path))
    assert left_out == {"generation_errors": 1, "invalid": 1}
    assert [metrics.ending(o) for o in outcomes] == [metrics.FIXED, metrics.WRONG_RESULT]
    card = metrics.report_card(outcomes)["all"]
    assert card["fixed_rate"] == 0.5 and card["wrong_result_rate"] == 0.5
    assert card["training_score"] == pytest.approx(RECORD_FIXED["score"] / 2)
    assert card["speed_ratio"] == pytest.approx(2.919 / 7.805)
    # The records do not say which calls ran without an error, so neither number is made up.
    assert card["tool_call_accuracy"] is None
    assert card["composite_score"] is None and card["composite_score_interval"] is None

    counted = [outcome_of_record({**record, "successful_tool_calls": 2}) for record in (RECORD_FIXED, RECORD_TRAP)]
    card = metrics.report_card(counted)["all"]
    assert card["tool_call_accuracy"] == 1.0
    assert card["composite_score"] == pytest.approx(metrics.composite_score(counted[0]) / 2)


def test_episode_record_must_be_graded_and_score_what_its_fields_give():
    with pytest.raises(ValueError, match="its fields give"):
        outcome_of_record({**RECORD_FIXED, "score": 0.9})
    with pytest.raises(ValueError, match="no completed, tool_calls, score"):
        outcome_of_record(RECORD_LOST)


def test_composite_score_weighs_the_four_parts():
    assert sum(metrics.COMPOSITE_WEIGHTS.values()) == pytest.approx(1.0)
    outcome = _outcome()
    assert metrics.speed_ratio(outcome) == 0.5
    assert metrics.tool_call_accuracy(outcome) == 0.75
    assert metrics.efficiency(outcome) == pytest.approx(0.5 * smallest_executor_resource() / 2.0 + 0.5 / 2)
    expected = 0.45 + 0.30 * 0.5 + 0.15 * metrics.efficiency(outcome) + 0.10 * 0.75
    assert metrics.composite_score(outcome) == pytest.approx(expected)
    assert metrics.composite_score(_outcome(completed=False)) == 0.0


def test_fixed_episode_without_a_time_is_left_out_of_the_speed_ratio():
    timed, untimed = _outcome(), _outcome(best_job_wall_s=None, score=0.5)
    assert metrics.ending(untimed) == metrics.FIXED
    assert metrics.speed_ratio(untimed) is None and metrics.speed_ratio(_outcome(final_job_wall_s=None)) is None
    assert metrics.composite_score(untimed) is None

    card = metrics.report_card([timed, untimed])["all"]
    assert card["fixed_rate"] == 1.0 and card["fixed_without_time"] == 1
    assert card["speed_ratio"] == metrics.speed_ratio(timed) == 0.5  # not pulled to 0.25 by a made-up 0
    assert card["speed_ratio_interval"] == (0.5, 0.5)
    assert card["training_score"] == pytest.approx((0.75 + 0.5) / 2)
    assert card["composite_score"] is None

    only_untimed = metrics.report_card([untimed])["all"]
    assert only_untimed["speed_ratio"] is None and only_untimed["speed_ratio_interval"] is None
    assert metrics.report_card([timed])["all"]["fixed_without_time"] == 0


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


def test_a_slow_start_ends_fixed_only_within_the_slow_factor_of_the_best_time_and_has_its_own_start_cause():
    best = 5.0
    sped_up = _outcome(task=metrics.SLOW, best_job_wall_s=best, final_job_wall_s=best * SLOW_FIXED_FACTOR)
    still_slow = dataclasses.replace(sped_up, final_job_wall_s=best * SLOW_FIXED_FACTOR + 0.1)
    assert (metrics.ending(sped_up), metrics.ending(still_slow)) == (metrics.FIXED, metrics.NOT_FIXED)
    assert metrics.ending(dataclasses.replace(still_slow, task="failure")) == metrics.FIXED
    assert metrics.start_cause(still_slow) == metrics.SLOW


def test_best_known_cell_is_the_tables_best_time_within_the_budget(table):
    for (job, budget), best in table.best_within_budget.items():
        cell = best_known_cell(table, job, budget)
        if best is None:
            assert cell is None
            continue
        rewrite, config = cell
        assert service.memory_rank(config[service.MEMORY_KEY]) <= service.memory_rank(budget)
        records = table.by_cell[(job, rewrite, service.cell_id(config))]
        correct = [
            r["job_wall_s"]
            for r in records
            if r["status"] == "success" and r["output_checksum"] == table.reference_checksum[job]
        ]
        assert len(correct) * 2 > len(records) and statistics.median(correct) == best
    assert None in table.best_within_budget.values()


def _unfixable(table, row):
    """Whether no code and config within ``row``'s memory budget gives its job's correct result."""
    budget = service.parse_job_id(row["spark_job_id"])[1] or service.GRID[service.MEMORY_KEY][-1]
    return table.best_within_budget[(row["job"], budget)] is None


def test_an_escalation_replays_to_the_score_the_run_paid_and_ends_by_whether_a_fix_existed(tmp_path, table, eval_rows):
    """An escalation scores 1 on a job no change within its budget fixes, and 0 on one a change fixes."""
    escalate = [("escalate", {"reason": "No change within the memory budget fixes the job."})]
    job_ids = [
        next(row["spark_job_id"] for row in eval_rows if _unfixable(table, row) is wanted) for wanted in (True, False)
    ]
    records = [_play([escalate], final_text=None, job_id=job_id) for job_id in job_ids]
    outcomes, _ = replay_episodes(_episodes(tmp_path, records), table)
    assert [(metrics.ending(o), o.score, metrics.composite_score(o)) for o in outcomes] == [
        (metrics.ESCALATED, 1.0, 1.0),
        (metrics.FALSE_ESCALATION, 0.0, 0.0),
    ]


def test_reference_policies_bound_the_report_card(table, eval_rows):
    cards = {
        name: metrics.report_card(play_reference_policy(policy, eval_rows, table))
        for name, policy in REFERENCE_POLICIES.items()
    }
    ceiling, floor = cards["best_known"], cards["rerun_only"]
    unfixable = sum(_unfixable(table, row) for row in eval_rows) / len(eval_rows)

    assert ceiling["all"]["n"] == floor["all"]["n"] == len(eval_rows)
    # The ceiling escalates exactly the jobs no change within their budget fixes and fixes all but a few of the rest:
    # a fix is one rerun, one draw of the best cell's runs, which on a slow start can miss the slow factor.
    assert 0 < ceiling["all"]["escalated_rate"] == pytest.approx(unfixable)
    assert ceiling["all"]["false_escalation_rate"] == 0
    assert ceiling["all"]["fixed_rate"] > 1 - unfixable - 0.01
    assert ceiling["all"]["speed_ratio"] > 0.95
    for group in ("start:config", "start:fault"):
        assert ceiling[group]["training_score"] > 0.95
    # A slow start pays at most 0.5, for closing the whole gap to the best time.
    assert 0.45 < ceiling["start:slow"]["training_score"] <= 0.5
    # A transient fault is fixed by a plain rerun; neither a config that fails nor a slow one changes by itself.
    assert floor["start:fault"]["fixed_rate"] == 1.0
    assert floor["start:config"]["fixed_rate"] < 0.05 and floor["start:slow"]["fixed_rate"] == 0
    assert floor["all"]["training_score"] < 0.2 < ceiling["all"]["composite_score"]


def test_evaluate_writes_the_cards_and_every_episode(tmp_path, capsys):
    trajectories = tmp_path / "trajectories.jsonl"
    write_trajectories_jsonl(str(trajectories), {}, [_play([[RAISE_RESULT_SIZE, ("rerun", {})]])])
    output = tmp_path / "report.json"

    evaluate.main(["--trajectories", f"model={trajectories}", "--output_path", str(output)])

    assert "| model | all | 1 |" in capsys.readouterr().out
    dump = json.loads(output.read_text())
    assert dump["cards"]["model"]["all"]["fixed_rate"] == 1.0
    assert dump["episodes"]["model"][0]["spark_job_id"] == COLLECT_BIG


def test_evaluate_scores_trajectories_and_episode_records_side_by_side(tmp_path, capsys):
    trajectories = tmp_path / "trajectories.jsonl"
    write_trajectories_jsonl(str(trajectories), {}, [_play([[RAISE_RESULT_SIZE, ("rerun", {})]])])
    records = tmp_path / "records.jsonl"
    records.write_text(json.dumps(RECORD_FIXED) + "\n" + json.dumps(RECORD_LOST) + "\n")

    evaluate.main(["--trajectories", f"a={trajectories}", "--episode_records", f"b={records}"])
    out = capsys.readouterr().out
    assert "| a | all | 1 |" in out and "| b | all | 1 |" in out
    assert "b: left out 1 generation errors, 0 invalid" in out
    assert "no time to compare" not in out

    untimed = tmp_path / "untimed.jsonl"
    untimed.write_text(json.dumps({**RECORD_FIXED, "best_job_wall_s": None, "score": 0.5}) + "\n")
    evaluate.main(["--episode_records", f"c={untimed}"])
    assert "c: 1 fixed episodes have no time to compare, left out of the speed ratio" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        evaluate.main(["--trajectories", f"a={trajectories}", "--episode_records", f"a={records}"])


def test_evaluate_ends_on_a_refused_file_with_its_run_and_the_reason(tmp_path, capsys):
    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text(json.dumps({**RECORD_FIXED, "score": 0.9}) + "\n")

    with pytest.raises(SystemExit):
        evaluate.main(["--episode_records", f"sft={tampered}"])
    assert f"sft ({tampered}): episode" in capsys.readouterr().err


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
