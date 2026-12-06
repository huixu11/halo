#!/usr/bin/env python
"""The SparkPilot Spark service on its packaged replay table (no Spark needed)."""

import asyncio
import json

import pytest

from halo.environments.registry import build_environment
from halo.environments.tasks.sparkpilot import SparkPilotEnvironment, SparkToolError, sparkpilot_score
from halo.environments.tasks.sparkpilot_service import client as service
from halo.environments.tasks.sparkpilot_service.grid import REWRITES

COLLECT_BIG = "collect_big|00ce3bef61|r0"  # fails: driver.maxResultSize too small
AGG_FAULT = "agg_skew|00ce3bef61|fault:kill_executors|r0"  # failed only because executors were killed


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


def test_every_dataset_row_starts_from_a_recorded_failure(table):
    for path in (service.TRAIN_PATH, service.EVAL_PATH):
        with open(path) as f:
            rows = [json.loads(line) for line in f]
        assert rows
        for row in rows:
            start = table.by_record[row["spark_job_id"]]
            assert start["status"] != "success", row["spark_job_id"]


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
