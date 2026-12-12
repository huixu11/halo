"""Average SparkPilot offline GRPO rewards over identical actions: within a group, candidates that make the same move
(the same text and tool calls, arguments compared as JSON) take their mean reward, so a group's spread reflects its
choice of action, not the turns sampled after it. Train with ``drop_degenerate_groups: true`` to skip tied groups.

    python scripts/environments/sparkpilot/action_rewards.py rows.jsonl averaged.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


def _arguments(call: Mapping[str, Any]) -> str:
    arguments = call.get("arguments")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    return json.dumps(arguments, sort_keys=True)


def resolve_action(completion: Sequence[Mapping[str, Any]]) -> tuple:
    """The move ``completion`` makes: per message its role, stripped text and tool calls with their arguments, without
    call ids."""
    return tuple(
        (
            message.get("role"),
            (message.get("content") or "").strip(),
            tuple(
                ((call.get("function") or call).get("name"), _arguments(call.get("function") or call))
                for call in message.get("tool_calls") or ()
            ),
        )
        for message in completion
    )


def average_action_rewards(row: Mapping[str, Any], *, digits: int = 6) -> dict[str, Any]:
    """``row`` with each completion's reward replaced by the mean reward of the completions in its group that make the
    same move, rounded to ``digits`` so averaged ties compare equal."""
    actions = [resolve_action(completion) for completion in row["completions"]]
    rewards = defaultdict(list)
    for action, reward in zip(actions, row["rewards"], strict=True):
        rewards[action].append(reward)
    return {**row, "rewards": [round(statistics.fmean(rewards[action]), digits) for action in actions]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("rows", help="Offline GRPO rows (JSONL) with completions and rewards")
    parser.add_argument("out", help="Rows with averaged rewards (JSONL)")
    args = parser.parse_args()
    if os.path.exists(args.out):
        parser.error(f"{args.out} exists: name a new file")
    changed = spread = total = 0
    with open(args.rows, encoding="utf-8") as src, open(args.out, "w", encoding="utf-8", newline="\n") as out:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            averaged = average_action_rewards(row)
            total += 1
            changed += averaged["rewards"] != row["rewards"]
            spread += len(set(averaged["rewards"])) > 1
            out.write(json.dumps(averaged, ensure_ascii=False) + "\n")
    print(f"{total} groups, rewards changed in {changed}, {spread} with a reward spread")


if __name__ == "__main__":
    main()
