#!/usr/bin/env python
"""SparkPilot episodes collected into offline GRPO rows (the path for Nemotron-H, where Halo refuses online and async
GRPO), with a scripted policy on the packaged replay table: no model, no Spark."""

import asyncio
import itertools
import json
from functools import partial

import httpx
import pytest
from openai import BadRequestError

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
# Untrainable turns: a call to no tool, and an empty answer.
UNKNOWN = offline.Turn("", (_call("no_such_tool"),))
EMPTY = offline.Turn("")
SETTINGS = {"model": "scripted"}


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


def test_untrainable_candidates_are_dropped_and_never_grow_the_trunk(env):
    async def policy(messages, tools, n):
        if len(messages) == 1:
            return [UNKNOWN, FIX, TRAP, EMPTY][:n]
        return await _policy(messages, tools, n)

    rows = asyncio.run(offline.collect_task(env, ROW, policy, group_size=4, branch_turns=2))
    names = [c[0]["tool_calls"][0]["function"]["name"] for c in rows[0]["completions"]]
    assert names == ["set_config", "apply_rewrite"]
    # The trunk takes the first scored candidate, the fix, not the unknown call sampled before it.
    assert rows[1]["prompt"][1]["tool_calls"][0]["function"]["name"] == "set_config"


def test_branch_past_the_end_of_its_replay_is_none(env):
    """The trunk's answer ends the episode at turn 1, so turn 3 is never reached."""
    tools = env.get_tools_schema()
    assert asyncio.run(offline._branch(env, ROW, _policy, tools, [ANSWER], FIX, 3)) is None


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


def _overflow():
    response = httpx.Response(400, request=httpx.Request("POST", "http://server/v1/chat/completions"))
    return BadRequestError(
        "This model's maximum context length is 32768 tokens. However, your prompt contains at least 32769 input "
        "tokens.",
        response=response,
        body=None,
    )


def test_context_overflow_ends_the_branch_unfinished_not_the_run(env):
    """The fix's continuation overflows: its branch scores as unfinished (below the trap's completed episode), and
    the overflow sampling the next group ends the task with the rows it has."""

    async def policy(messages, tools, n):
        if len(messages) == 1:
            return [FIX, TRAP][:n]
        if messages[1]["tool_calls"][0]["function"]["name"] == "set_config":
            raise _overflow()
        return await _policy(messages, tools, n)

    episodes = []
    rows = asyncio.run(offline.collect_task(env, ROW, policy, group_size=2, branch_turns=3, episodes=episodes))
    assert [row["turn"] for row in rows] == [0]
    fix_reward, trap_reward = rows[0]["rewards"]
    assert fix_reward < 0.5 and trap_reward < 0.5
    assert sorted(grade for grade, _ in episodes) == [0.0, 0.0]


def test_other_policy_errors_propagate(env):
    async def policy(messages, tools, n):
        raise RuntimeError("server down")

    with pytest.raises(RuntimeError, match="server down"):
        asyncio.run(offline.collect_task(env, ROW, policy, group_size=2, branch_turns=1))


def test_sft_rows_keep_well_scored_episodes_once(env):
    episodes = []
    asyncio.run(offline.collect_task(env, ROW, _policy, group_size=3, branch_turns=2, episodes=episodes))
    rows = offline.sft_rows(episodes, env.get_tools_schema())
    # Only the fix's episode scores 0.5 or more; turn 1 replays it, so its turns repeat and are written once.
    assert [len(row["messages"]) for row in rows] == [2, 4, 6]
    # The filter reads the grade: the trap's episode earns tool-call shaping, but its wrong result grades 0.
    assert offline.sft_rows(episodes, env.get_tools_schema(), min_score=0.01) == rows
    assert all(row["messages"][-1]["role"] == "assistant" and row["tools"] for row in rows)
    assert rows[0]["messages"][-1]["reasoning_content"] == "Too big."
    assert "reasoning_content" not in rows[1]["messages"][1]  # history as the engine saw it, reasoning dropped
    assert offline.sft_rows(episodes, env.get_tools_schema(), min_score=0.0)[3:]  # the trap's turns, at any score


def test_collect_appends_and_resumes(env, tmp_path):
    out, sft_out = tmp_path / "rows.jsonl", tmp_path / "sft.jsonl"

    def collect(settings=SETTINGS):
        return asyncio.run(
            offline.collect(
                [ROW],
                _policy,
                str(out),
                env=env,
                group_size=3,
                branch_turns=2,
                sft_out_path=str(sft_out),
                settings=settings,
            )
        )

    assert collect() == 2
    rows, sft = out.read_text(), sft_out.read_text()
    assert len(rows.splitlines()) == 2 and len(sft.splitlines()) == 3
    done = tmp_path / "rows.jsonl.done"
    listed = done.read_text()
    # A crash after writing part of another dataset row, and part of its <out>.done line.
    for path, tail in ((out, '{"torn": '), (sft_out, '{"torn": '), (done, "other|job\t12")):
        with open(path, "a") as f:
            f.write(tail)
    assert collect() == 0  # <out>.done lists the row; the torn tails are cut off
    assert (out.read_text(), sft_out.read_text(), done.read_text()) == (rows, sft, listed)

    with pytest.raises(ValueError, match="model differ"):
        collect({"model": "another"})


def test_output_without_recorded_settings_is_refused(env, tmp_path):
    out = tmp_path / "rows.jsonl"
    out.write_text("")
    with pytest.raises(ValueError, match="meta.json"):
        asyncio.run(offline.collect([ROW], _policy, str(out), env=env, settings=SETTINGS))


def test_tool_parser_watch_raises_when_no_call_is_ever_parsed():
    async def unparsed(messages, tools, n):
        return [offline.Turn("<tool_call>\n<function=rerun>\n</function>\n</tool_call>")] * n

    watched = offline.watch_tool_parser(unparsed, limit=4)
    asyncio.run(watched([], [], 3))
    with pytest.raises(RuntimeError, match="tool-call-parser"):
        asyncio.run(watched([], [], 1))

    # One parsed call disarms it: a later answer with no call is a normal final turn.
    seen = offline.watch_tool_parser(_policy, limit=2)
    asyncio.run(seen([{"role": "user", "content": "go"}, {"role": "tool"}], [], 1))
    for _ in range(3):
        asyncio.run(seen([{"role": "user"}, {"role": "tool", "name": "rerun"}], [], 1))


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
