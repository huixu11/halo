"""SparkPilot offline GRPO rows with rewards averaged over identical actions: candidates of a group that make the same
move share their mean reward, call ids and argument key order do not split a move, and other moves keep their own."""

import json

import pytest

from scripts.environments.sparkpilot.action_rewards import average_action_rewards


def _set_config(call_id, arguments):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": "set_config", "arguments": arguments}}
            ],
        }
    ]


MEMORY = json.dumps({"key": "spark.executor.memory", "value": "2g"})
MEMORY_REORDERED = json.dumps({"value": "2g", "key": "spark.executor.memory"})
PARTITIONS = json.dumps({"key": "spark.sql.shuffle.partitions", "value": "200"})


def test_identical_moves_share_their_mean_reward():
    row = {
        "prompt": [{"role": "user", "content": "Fix the job."}],
        "completions": [_set_config("a", MEMORY), _set_config("b", MEMORY_REORDERED), _set_config("c", PARTITIONS)],
        "rewards": [1.0, 1.2, 0.3],
        "turn": 1,
    }

    averaged = average_action_rewards(row)

    assert averaged["rewards"] == [1.1, 1.1, 0.3]
    assert averaged["completions"] == row["completions"]
    assert averaged["turn"] == 1
    assert row["rewards"] == [1.0, 1.2, 0.3]


def test_text_differences_keep_moves_apart():
    row = {
        "completions": [
            [{"role": "assistant", "content": "The memory budget was too small."}],
            [{"role": "assistant", "content": "  The memory budget was too small.\n"}],
            [{"role": "assistant", "content": "The driver ran out of memory."}],
        ],
        "rewards": [0.9, 0.7, 0.2],
    }

    assert average_action_rewards(row)["rewards"] == [0.8, 0.8, 0.2]


def test_averaged_ties_compare_equal_after_rounding():
    row = {"completions": [_set_config(str(i), MEMORY) for i in range(3)], "rewards": [0.1, 0.2, 0.4]}

    rewards = average_action_rewards(row)["rewards"]

    assert len(set(rewards)) == 1
    assert rewards[0] == round((0.1 + 0.2 + 0.4) / 3, 6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
