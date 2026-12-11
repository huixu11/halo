#!/usr/bin/env python
"""Open-SWE-Traces trajectories as general agent SFT rows: each row keeps the task, a window of the turns before one
sampled assistant turn that fits the size budget and starts at an assistant turn, and that turn with its reasoning;
rendered through the Nemotron template, only that turn trains."""

import json
import random

import pytest

from halo.data.chat_render import render_conversation
from halo.data.completion_spans import resolve_completion_spans
from scripts.environments.sparkpilot.open_swe_traces import window_rows
from tests.common.models import NEMOTRON_3_5_LIGHTNING
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "execute_bash",
            "description": "Run a command.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    }
]


def _call(command):
    return [
        {
            "id": f"c-{command}",
            "type": "function",
            "function": {"name": "execute_bash", "arguments": json.dumps({"command": command})},
        }
    ]


def _trajectory(steps=5, output="ok"):
    messages = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Fix the bug."}]
    for step in range(steps):
        messages.append(
            {"role": "assistant", "content": "", "reasoning_content": f"why {step}", "tool_calls": _call(f"ls {step}")}
        )
        messages.append({"role": "tool", "content": output, "reasoning_content": None, "tool_calls": None})
    messages.append({"role": "assistant", "content": "Done.", "reasoning_content": "all fixed", "tool_calls": None})
    return messages


def _rows(messages, **kwargs):
    options = {"turns": 100, "max_chars": 100_000, "max_tool_chars": 4000, "rng": random.Random(0)} | kwargs
    return window_rows(messages, TOOLS, **options)


def test_each_row_is_head_window_and_one_sampled_turn():
    rows = _rows(_trajectory())
    assert len(rows) == 6  # every assistant turn, once
    for row in rows:
        *context, target = row["messages"]
        assert [m["content"] for m in context[:2]] == ["You are an agent.", "Fix the bug."]
        assert target["role"] == "assistant" and target["reasoning_content"]
        assert all("reasoning_content" not in m for m in context)  # history renders without reasoning
        assert row["tools"] == TOOLS
    # The last row holds the whole trajectory: nothing was cut.
    assert len(rows[-1]["messages"]) == len(_trajectory())
    assert rows[-1]["messages"][-1] == {"role": "assistant", "content": "Done.", "reasoning_content": "all fixed"}


def test_window_fits_the_budget_and_starts_at_an_assistant_turn():
    messages = _trajectory(steps=8, output="x" * 500)
    full = _rows(messages)[-1]
    budget = len(json.dumps(full["messages"])) // 2
    row = _rows(messages, max_chars=budget)[-1]
    assert sum(len(json.dumps(m)) for m in row["messages"]) <= budget
    assert 2 < len(row["messages"]) < len(full["messages"])
    assert row["messages"][2]["role"] == "assistant"  # no tool result without its call
    # The window is the most recent turns, ending right before the sampled one.
    assert row["messages"][-2] == full["messages"][-2]


def test_long_tool_results_are_cut_with_a_note():
    row = _rows(_trajectory(output="y" * 5000), max_tool_chars=100)[-1]
    tool = next(m for m in row["messages"] if m["role"] == "tool")
    assert tool["content"] == "y" * 100 + "\n[... 4900 characters cut]"


def test_a_turn_that_overruns_alone_and_a_trajectory_without_turns_yield_no_row():
    assert _rows(_trajectory(), max_chars=50) == []
    assert _rows(_trajectory()[:2]) == []


def test_only_the_sampled_turn_trains_under_the_nemotron_template():
    tokenizer = load_cached_tokenizer(NEMOTRON_3_5_LIGHTNING)
    tokenizer.chat_template = (REPO_ROOT / "jinja-templates/nemotron/nemotron-3.5-lightning.jinja").read_text()
    row = _rows(_trajectory(), turns=1, rng=random.Random(3))[0]
    text = render_conversation(tokenizer, row["messages"], row, conversation_field="messages", tools_field="tools")
    ids = tokenizer(text, add_special_tokens=False).input_ids
    marker = tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids
    eos = frozenset({tokenizer.convert_tokens_to_ids("<|im_end|>")})
    starts, ends = resolve_completion_spans(ids, marker, eos, train_on_last_assistant_only=True)
    trained = tokenizer.decode(ids[starts[0] : ends[0] + 1])
    assert len(starts) == 1
    assert row["messages"][-1]["reasoning_content"] in trained and "<tool_response>" not in trained


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
