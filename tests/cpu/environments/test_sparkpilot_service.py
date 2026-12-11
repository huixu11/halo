#!/usr/bin/env python
"""The SparkPilot Spark service on its packaged replay table (no Spark needed)."""

import asyncio
import json

import pytest

from halo.environments.registry import build_environment
from halo.environments.tasks.sparkpilot import SparkPilotEnvironment, SparkToolError, sparkpilot_score
from halo.environments.tasks.sparkpilot_service import client as service
from halo.environments.tasks.sparkpilot_service import dataset
from halo.environments.tasks.sparkpilot_service.grid import GRID, REWRITES

COLLECT_BIG = "collect_big|00ce3bef61|r0"  # fails: driver.maxResultSize too small
AGG_FAULT = "agg_skew|00ce3bef61|fault:kill_executors|r0"  # failed only because executors were killed
AGG_512M = "agg_skew|00da627d9e|r0"  # fails at 512m executors; no code or config fixes agg_skew within 512m


@pytest.fixture(scope="module")
def table():
    return service.ReplayTable.from_files(service.REPLAY_PATHS, service.PLANS_PATH, service.SKEW_PATH)


def _client(table, **kwargs):
    return service.ReplaySparkToolsClient(table, **kwargs)


def test_packaged_table_has_every_job_and_rewrite(table):
    assert set(table.best_job_wall_s) == set(REWRITES)
    assert all(t > 0 for t in table.best_job_wall_s.values())
    for job, rewrites in REWRITES.items():
        for rewrite in ("none", *rewrites):
            assert any(k[:2] == (job, rewrite) for k in table.by_cell), (job, rewrite)


def test_every_dataset_row_starts_from_a_run_of_its_task(table):
    for path in (service.TRAIN_PATH, service.EVAL_PATH):
        with open(path) as f:
            rows = [json.loads(line) for line in f]
        assert rows
        for row in rows:
            record_id, budget = service.parse_job_id(row["spark_job_id"])
            start = table.by_record[record_id]
            assert (start["status"] == "success") == (row["task"] == "slow"), row["spark_job_id"]
            assert budget == row["memory_budget"]
            assert GRID[service.MEMORY_KEY].index(start["config"][service.MEMORY_KEY]) <= GRID[
                service.MEMORY_KEY
            ].index(budget)


def test_dataset_holds_starts_with_and_without_a_fix_within_budget(table):
    for path in (service.TRAIN_PATH, service.EVAL_PATH):
        with open(path) as f:
            rows = [json.loads(line) for line in f]
        fixable = [table.best_within_budget[(row["job"], row["memory_budget"])] is not None for row in rows]
        assert any(fixable) and not all(fixable), path
        assert all(
            row["job"] == "agg_skew" and row["memory_budget"] == "512m"
            for row, ok in zip(rows, fixable, strict=True)
            if not ok
        )


def test_best_time_and_fix_are_taken_within_the_memory_budget(table):
    assert table.best_within_budget[("agg_skew", "512m")] is None
    assert table.best_within_budget[("agg_skew", "2g")] == table.best_job_wall_s["agg_skew"]
    tight, loose = (table.best_within_budget[("broadcast_join", b)] for b in ("512m", "2g"))
    assert tight > loose, "a tighter budget cannot reach a faster best"


def test_memory_budget_is_enforced_and_escalation_is_graded_by_it(table):
    async def run():
        client = _client(table)
        stuck = service.scenario_id(AGG_512M, "512m")
        assert "Memory budget: spark.executor.memory at most 512m" in await client.get_summary(
            job_id=stuck, session_id="stuck"
        )
        with pytest.raises(SparkToolError, match="over this job's memory budget of 512m"):
            await client.set_config(job_id=stuck, session_id="stuck", key="spark.executor.memory", value="1g")
        await client.escalate(job_id=stuck, session_id="stuck", reason="agg_skew needs more than 512m per executor")
        outcome = client.outcome(job_id=stuck, session_id="stuck")
        assert outcome["escalated"] and not outcome["fixable"] and outcome["best_job_wall_s"] is None
        assert sparkpilot_score(outcome) == 1.0

        roomy = service.scenario_id(AGG_512M, "2g")
        await client.escalate(job_id=roomy, session_id="roomy", reason="gave up")
        outcome = client.outcome(job_id=roomy, session_id="roomy")
        assert outcome["escalated"] and outcome["fixable"] and sparkpilot_score(outcome) == 0.0

        await client.set_config(job_id=roomy, session_id="fix", key="spark.executor.memory", value="2g")
        assert not client.outcome(job_id=roomy, session_id="fix")["escalated"]

        with pytest.raises(service.SparkReplayMiss, match="above its own memory budget"):
            await client.get_summary(job_id=service.scenario_id(COLLECT_BIG, "512m"), session_id="above")
        with pytest.raises(service.SparkReplayMiss, match="Unknown executor memory budget"):
            await client.get_summary(job_id=f"{COLLECT_BIG}|budget:3g", session_id="off-grid")

    asyncio.run(run())


def test_correct_rewrite_scores_and_trap_rewrite_does_not(table):
    async def run():
        client = _client(table, max_reruns=8)
        assert "maxResultSize" in await client.get_summary(job_id=COLLECT_BIG, session_id="fixed")
        await client.apply_rewrite(job_id=COLLECT_BIG, session_id="fixed", rewrite="checksum_on_executors")
        await client.rerun(job_id=COLLECT_BIG, session_id="fixed", idempotency_key="k1")
        fixed = client.outcome(job_id=COLLECT_BIG, session_id="fixed")
        assert fixed["final_correct"] and fixed["final_rewrite"] == "checksum_on_executors"
        assert sparkpilot_score(fixed) > 0.5

        await client.apply_rewrite(job_id=COLLECT_BIG, session_id="trap", rewrite="sample_rows")
        await client.rerun(job_id=COLLECT_BIG, session_id="trap", idempotency_key="k1")
        trap = client.outcome(job_id=COLLECT_BIG, session_id="trap")
        assert trap["final_status"] == "success" and not trap["final_correct"]
        assert sparkpilot_score(trap) == 0.0

    asyncio.run(run())


def test_config_fix_and_fault_start(table):
    async def run():
        client = _client(table)
        await client.set_config(job_id=COLLECT_BIG, session_id="cfg", key="spark.driver.maxResultSize", value="1g")
        await client.rerun(job_id=COLLECT_BIG, session_id="cfg", idempotency_key="k1")
        assert client.outcome(job_id=COLLECT_BIG, session_id="cfg")["final_correct"]

        assert "skew" in (await client.inspect_skew(job_id=AGG_FAULT, session_id="fault")).lower()
        await client.rerun(job_id=AGG_FAULT, session_id="fault", idempotency_key="k1")
        outcome = client.outcome(job_id=AGG_FAULT, session_id="fault")
        assert outcome["start_fault"] == "kill_executors"
        assert outcome["final_status"] is not None

    asyncio.run(run())


def test_rewrite_menu_and_rerun_budget_are_enforced(table):
    async def run():
        client = _client(table, max_reruns=1)
        with pytest.raises(SparkToolError, match="rewrite must be one of"):
            await client.apply_rewrite(job_id=COLLECT_BIG, session_id="s", rewrite="salt_keys")
        await client.rerun(job_id=COLLECT_BIG, session_id="s", idempotency_key="k1")
        with pytest.raises(SparkToolError):
            await client.rerun(job_id=COLLECT_BIG, session_id="s", idempotency_key="k2")

    asyncio.run(run())


def test_builtin_sparkpilot_environment_uses_the_packaged_table():
    env = build_environment("sparkpilot", {"max_reruns": 3})
    assert isinstance(env, SparkPilotEnvironment)
    assert env.client.max_reruns == 3
    assert set(env.config_options) == set(service.CONFIG_OPTIONS)
    assert env.rewrite_options[0] == "none"
    assert set(env.rewrite_options) == {"none", *(name for menu in REWRITES.values() for name in menu)}
    env.close()


def test_builtin_sparkpilot_get_summary_returns_recorded_failure():
    async def run():
        env = build_environment("sparkpilot", {"backend": "replay"})
        try:
            episode_ids, _ = await env.reset_async(["Diagnose this Spark job"], [{"spark_job_id": COLLECT_BIG}])
            tool_call = {
                "id": "call-summary",
                "type": "function",
                "function": {"name": "get_summary", "arguments": "{}"},
            }
            await env.step_async(episode_ids, [""], [{"tool_calls": [tool_call]}])

            observation = env.get_trajectories(episode_ids)[0].messages[-1]
            assert observation.role == "tool"
            assert observation.tool_call_id == "call-summary"
            assert "Job: collect_big." in observation.content
            assert "is bigger than spark.driver.maxResultSize" in observation.content
        finally:
            env.close()
            await asyncio.sleep(0)

    asyncio.run(run())


def test_builtin_sparkpilot_set_config_takes_values_as_text(table):
    """The ``value`` schema declares no type, so vLLM's qwen3_coder parser passes every value as text."""
    start = table.by_record[COLLECT_BIG]["config"]

    async def run():
        env = build_environment("sparkpilot", {"backend": "replay"})
        try:
            episode_ids, _ = await env.reset_async(["Diagnose this Spark job"], [{"spark_job_id": COLLECT_BIG}])
            for key, text, grid in (
                ("spark.sql.shuffle.partitions", "32", "32"),
                ("spark.executor.cores", "4", "4"),
                ("spark.sql.adaptive.enabled", "True", "true"),
            ):
                arguments = json.dumps({"key": key, "value": text})
                tool_call = {
                    "id": "call",
                    "type": "function",
                    "function": {"name": "set_config", "arguments": arguments},
                }
                await env.step_async(episode_ids, [""], [{"tool_calls": [tool_call]}])
                observation = env.get_trajectories(episode_ids)[0].messages[-1].content
                assert observation.startswith(f"Set {key} = {grid} (was {start[key]})."), observation
        finally:
            env.close()
            await asyncio.sleep(0)

    asyncio.run(run())


def test_client_set_config_reads_text_as_a_replayed_trajectory_records_it(table):
    """A trajectory's replay calls the client with the arguments as the engine parsed them, text included."""

    async def run():
        client = _client(table)
        text = await client.set_config(
            job_id=COLLECT_BIG, session_id="s", key="spark.sql.adaptive.enabled", value="true"
        )
        assert text.startswith("Set spark.sql.adaptive.enabled = true (was false)")
        with pytest.raises(SparkToolError, match="spark.sql.shuffle.partitions must be integer, got str"):
            await client.set_config(
                job_id=COLLECT_BIG, session_id="s", key="spark.sql.shuffle.partitions", value='"32"'
            )
        with pytest.raises(SparkToolError, match=r"must be one of \(4, 32, 200\)"):
            await client.set_config(job_id=COLLECT_BIG, session_id="s", key="spark.sql.shuffle.partitions", value="64")

    asyncio.run(run())


def test_the_packaged_dataset_is_every_failure_and_slow_start_build_rows_finds(table):
    rows = dataset.build_rows(table)
    packaged = []
    for path in (service.TRAIN_PATH, service.EVAL_PATH):
        with open(path) as f:
            packaged += [(row["task"], row["spark_job_id"]) for row in map(json.loads, f)]
    assert sorted((r["task"], r["spark_job_id"]) for r in rows) == sorted(packaged)
    slow = [r for r in rows if r["task"] == "slow"]
    assert slow
    for row in slow:
        record_id, budget = service.parse_job_id(row["spark_job_id"])
        start = table.by_record[record_id]
        median = table.correct_cell_job_wall_s[(start["job"], "none", start["cell_id"])]
        assert median >= dataset.SLOW_FACTOR * table.best_within_budget[(start["job"], budget)]
        assert row["prompt"] == dataset.SLOW_PROMPT.format(job=start["job"])


def test_the_outcome_names_the_task_and_the_start_cells_median(table):
    rows = dataset.build_rows(table)
    client = _client(table)
    for task in ("failure", "slow"):
        row = next(r for r in rows if r["task"] == task)
        start = table.by_record[service.parse_job_id(row["spark_job_id"])[0]]
        outcome = client.outcome(job_id=row["spark_job_id"], session_id=task)
        assert outcome["task"] == task
        assert outcome["start_cell_job_wall_s"] == table.correct_cell_job_wall_s.get(
            (start["job"], "none", start["cell_id"])
        )
    assert outcome["start_cell_job_wall_s"] > outcome["best_job_wall_s"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
