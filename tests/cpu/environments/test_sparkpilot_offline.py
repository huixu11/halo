#!/usr/bin/env python
"""SparkPilot episodes collected into offline GRPO rows (the path for Nemotron-H, where Halo refuses online and async
GRPO), with a scripted policy on the packaged replay table: no model, no Spark."""

import asyncio
import itertools
import json
from functools import partial

import pytest

from halo.data.chat_render import render_chat_template
from halo.data.conversation import chat_template_kwargs
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.environments.tasks.sparkpilot import SparkInfraError
from halo.environments.tasks.sparkpilot_service import offline
from halo.environments.tasks.sparkpilot_service.client import build_environment
from tests.common.models import NEMOTRON_3_5_LIGHTNING
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

NEMOTRON_3_5_LIGHTNING_BASE = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16"
ROW = {"prompt": "The Spark job `collect_big` failed. Fix it.", "spark_job_id": "collect_big|00ce3bef61|r0"}
_ids = itertools.count()


def _call(name, **arguments):
    return {
        "id": f"call{next(_ids)}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


FIX = offline.Turn("", (_call("set_config", key="spark.driver.maxResultSize", value="1g"),), reasoning="Too big.")
TRAP = offline.Turn("", (_call("apply_rewrite", rewrite="sample_rows"),))
CUT = offline.Turn("partial", finish_reason="length")
RERUN = offline.Turn("", (_call("rerun"),))
ANSWER = offline.Turn("The result was over maxResultSize; I raised it.")


async def _policy(messages, tools, n):
    """Turn 0 offers a fix, a wrong-result rewrite and a cut turn; after that it reruns once and answers."""
    if len(messages) == 1:
        return [(FIX, TRAP, CUT)[i % 3] for i in range(n)]
    if messages[-1].get("name") == "rerun":
        return [ANSWER] * n
    return [RERUN] * n


@pytest.fixture
def env():
    env = build_environment()
    yield env
    env.close()


def test_rows_are_decision_points_with_one_assistant_turn_per_completion(env):
    rows = asyncio.run(offline.collect_task(env, ROW, _policy, group_size=3, branch_turns=3))
    assert [row["turn"] for row in rows] == [0, 1, 2]
    for row in rows:
        assert row["tools"] == env.get_tools_schema()
        assert len(row["completions"]) == len(row["rewards"]) >= 2
        assert all(len(c) == 1 and c[0]["role"] == "assistant" for c in row["completions"])
    first = rows[0]
    assert len(first["prompt"]) == 1  # the user turn; no system prompt configured
    # The cut candidate is dropped; the fix outscores the wrong-result rewrite.
    names = [c[0]["tool_calls"][0]["function"]["name"] for c in first["completions"]]
    assert names == ["set_config", "apply_rewrite"]
    assert first["completions"][0][0]["reasoning_content"] == "Too big."
    assert first["rewards"][0] > 0.5 > first["rewards"][1]
    # Later turns branch off the trunk (the first candidate): the prompt holds the fix and its tool result.
    assert [m["role"] for m in rows[1]["prompt"]] == ["user", "assistant", "tool"]
    assert "maxResultSize" in rows[1]["prompt"][2]["content"]


def test_invalid_branches_are_dropped(env):
    real_outcome = env.client.outcome

    def outcome(*, job_id, session_id):
        result = real_outcome(job_id=job_id, session_id=session_id)
        if result["final_rewrite"] == "sample_rows":
            raise SparkInfraError("lost the replay table")
        return result

    env.client.outcome = outcome
    # The trap branch grades invalid and the cut turn is dropped: one candidate left, so no group.
    assert asyncio.run(offline.collect_task(env, ROW, _policy, group_size=3, branch_turns=1)) == []


def test_sft_rows_keep_well_scored_episodes_once(env):
    episodes = []
    asyncio.run(offline.collect_task(env, ROW, _policy, group_size=3, branch_turns=2, episodes=episodes))
    rows = offline.sft_rows(episodes, env.get_tools_schema())
    # Only the fix's episode scores 0.5 or more; turn 1 replays it, so its turns repeat and are written once.
    assert [len(row["messages"]) for row in rows] == [2, 4, 6]
    assert all(row["messages"][-1]["role"] == "assistant" and row["tools"] for row in rows)
    assert rows[0]["messages"][-1]["reasoning_content"] == "Too big."
    assert "reasoning_content" not in rows[1]["messages"][1]  # history as the engine saw it, reasoning dropped
    assert offline.sft_rows(episodes, env.get_tools_schema(), min_reward=0.0)[3:]  # the trap's turns, at any score


def test_collect_appends_and_resumes(env, tmp_path):
    out, sft_out = tmp_path / "rows.jsonl", tmp_path / "sft.jsonl"

    def collect():
        return asyncio.run(
            offline.collect([ROW], _policy, str(out), env=env, group_size=3, branch_turns=2, sft_out_path=str(sft_out))
        )

    assert collect() == 2
    assert collect() == 0  # <out>.done lists the row
    assert len(out.read_text().splitlines()) == 2
    assert len(sft_out.read_text().splitlines()) == 3


def test_rows_render_with_nemotron_template(env):
    tokenizer = load_cached_tokenizer(NEMOTRON_3_5_LIGHTNING)
    rows = asyncio.run(offline.collect_task(env, ROW, _policy, group_size=3, branch_turns=2))
    row = rows[1]
    # What scripts/training/grpo/offline.py's render_offline_grpo_row does with `tools_field: tools`.
    kwargs = chat_template_kwargs(row, interleaved_thinking=False, tools_field="tools", reasoning_effort_field=None)
    prompt, completions = render_prompt_completions(
        partial(render_chat_template, tokenizer, **kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    assert "<tool_response>" in prompt and "set_config" in prompt
    # Only the sampled turn is supervised: no tool output in any completion.
    assert all("<function=rerun>" in c and "tool_response" not in c for c in completions)


def test_vendored_template_is_the_lightning_release_template():
    """The Base release ships none; the SFT and offline GRPO recipes for it set the instruct release's."""
    template = REPO_ROOT / "jinja-templates/nemotron/nemotron-3.5-lightning.jinja"
    assert template.read_text(encoding="utf-8") == load_cached_tokenizer(NEMOTRON_3_5_LIGHTNING).chat_template
    assert not load_cached_tokenizer(NEMOTRON_3_5_LIGHTNING_BASE).chat_template


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
