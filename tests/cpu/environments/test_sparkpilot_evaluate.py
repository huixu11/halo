#!/usr/bin/env python
"""SparkPilot evaluation of a policy: whole episodes graded as training grades them, then summarized. A scripted
policy on the packaged replay table: no model, no Spark."""

import asyncio
import json
import os

import httpx
import pytest
from openai import APITimeoutError

from halo.environments.tasks.sparkpilot_service import evaluate
from halo.environments.tasks.sparkpilot_service.client import build_environment
from halo.environments.tasks.sparkpilot_service.offline import Turn

# Three recorded starts of one failing cell (driver.maxResultSize too small), one per plan.
CELL = "collect_big|00ce3bef61"
FIX = {"prompt": "fix", "spark_job_id": f"{CELL}|r0", "task": "failure", "job": "collect_big", "fault": "none"}
TRAP = {**FIX, "prompt": "trap", "spark_job_id": f"{CELL}|r1"}
# Asks for a config key off the allowlist first, then fixes the job as FIX does.
SLIP = {**FIX, "prompt": "slip"}
CRASH = {**FIX, "prompt": "crash", "spark_job_id": f"{CELL}|r2"}
# Fixes the config, then the server times out before the rerun.
STALL = {**FIX, "prompt": "stall"}
SETTINGS = {"model": "scripted"}


def _call(name, **arguments):
    return {"id": f"call-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


async def _policy(messages, tools, n):
    """By the prompt: raise maxResultSize, or switch to the wrong-result rewrite, or fail like a dead server, or
    first try a key off the allowlist; then rerun once and answer."""
    plan = messages[0]["content"]
    last = messages[-1]
    if plan == "crash":
        raise ConnectionError("policy server down")
    if plan == "stall" and last["role"] == "tool":
        raise APITimeoutError(request=httpx.Request("POST", "http://server/v1/chat/completions"))
    if last.get("name") == "rerun":
        return [Turn("Done.")] * n
    if plan == "slip" and last["role"] != "tool":
        return [Turn("", (_call("set_config", key="spark.not.allowlisted", value="1g"),))] * n
    if last["role"] == "tool" and not last["content"].startswith("Error"):
        return [Turn("", (_call("rerun"),))] * n
    if plan == "trap":
        return [Turn("", (_call("apply_rewrite", rewrite="sample_rows"),))] * n
    return [Turn("", (_call("set_config", key="spark.driver.maxResultSize", value="1g"),))] * n


@pytest.fixture
def env():
    env = build_environment()
    yield env
    env.close()


def test_episode_record_is_graded_like_training(env):
    record = asyncio.run(evaluate.run_episode(env, FIX, _policy))
    assert record["completed"] and not record["invalid"] and not record["truncated"]
    assert record["final_correct"] and record["final_status"] == "success"
    assert 0.5 < record["score"] <= 1.0
    assert record["reruns"] == 1 and record["config_changes"] == 1 and record["tool_calls"] == 2
    assert record["final_config"]["spark.driver.maxResultSize"] == "1g"

    assert record["successful_tool_calls"] == 2

    slip = asyncio.run(evaluate.run_episode(env, SLIP, _policy))
    assert slip["final_correct"] and (slip["tool_calls"], slip["successful_tool_calls"]) == (3, 2)

    trap = asyncio.run(evaluate.run_episode(env, TRAP, _policy))
    assert trap["final_status"] == "success" and not trap["final_correct"] and trap["score"] == 0.0


def test_request_fault_is_graded_unfinished_not_lost(env):
    record = asyncio.run(evaluate.run_episode(env, STALL, _policy))
    assert "error" not in record and record["request_fault"].startswith("APITimeoutError")
    assert not record["completed"] and record["score"] == 0.0 and record["config_changes"] == 1
    summary = evaluate.summarize([record])["overall"]
    assert (summary["graded"], summary["lost"], summary["request_faults"], summary["fixed_rate"]) == (1, 0, 1, 0.0)


def test_environment_error_stops_the_evaluation(env):
    async def broken_step(*args, **kwargs):
        raise KeyError("environment bug")

    env.step_async = broken_step
    with pytest.raises(KeyError, match="environment bug"):
        asyncio.run(evaluate.run_episode(env, FIX, _policy))


def test_summary_and_resume(env, tmp_path):
    out = str(tmp_path / "eval.jsonl")
    summary = asyncio.run(evaluate.evaluate([FIX, TRAP, CRASH], _policy, out, env=env, samples=2, settings=SETTINGS))
    overall = summary["overall"]
    assert (overall["episodes"], overall["graded"], overall["lost"]) == (6, 4, 2)
    assert overall["fixed_rate"] == 0.5
    assert overall["tool_call_accuracy"] == 1.0
    assert overall["mean_final_job_wall_s"] > 0  # over the correct episodes only
    assert summary["execution"].startswith("replay:")
    assert set(summary["by_job"]) == {"collect_big"} and set(summary["by_fault"]) == {"none"}
    assert set(summary["by_task"]) == {"failure"}
    with open(out + ".summary.json") as f:
        assert json.load(f) == summary

    # A rerun keeps the graded episodes and retries only the lost ones.
    again = asyncio.run(evaluate.evaluate([FIX, TRAP, CRASH], _policy, out, env=env, samples=2, settings=SETTINGS))
    assert again["overall"]["episodes"] == 6 and again["overall"]["graded"] == 4
    assert os.path.getsize(out) > 0

    # The same file under another model would count the first model's episodes as this one's.
    with pytest.raises(ValueError, match="model differ"):
        asyncio.run(evaluate.evaluate([FIX], _policy, out, env=env, settings={"model": "sft"}))


def test_rows_must_have_distinct_job_ids(env, tmp_path):
    with pytest.raises(ValueError, match="spark_job_id"):
        asyncio.run(evaluate.evaluate([FIX, FIX], _policy, str(tmp_path / "eval.jsonl"), env=env, settings=SETTINGS))


def test_a_slow_start_is_fixed_only_within_the_factor_of_the_best_time():
    slow = {"task": "slow", "final_correct": True, "completed": True, "best_job_wall_s": 3.0, "score": 0.0}
    slow |= {"tool_calls": 1, "successful_tool_calls": 1, "reward": 0.0, "turns": 1, "reruns": 1, "spark_seconds": 1.0}
    near = slow | {"final_job_wall_s": 3.0 * evaluate.SLOW_FIXED_FACTOR}
    far = slow | {"final_job_wall_s": 3.0 * evaluate.SLOW_FIXED_FACTOR + 0.01}
    failure = far | {"task": "failure"}  # a failed start is fixed by any correct last rerun
    summary = evaluate.summarize([near, far, failure])
    assert summary["by_task"]["slow"]["fixed_rate"] == 0.5
    assert summary["by_task"]["failure"]["fixed_rate"] == 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
