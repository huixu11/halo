"""What the text and the page of SparkPilot runs side by side both read off the runs: whether an episode was scored
and how many of a run's episodes were, the prompt an episode opens with and the turns after it, the groups any run
reports and whether the runs ran from other commits."""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def is_scored(episode: Mapping[str, Any]) -> bool:
    """Whether ``episode``, as a run's report gives it, was scored: judged and not marked invalid."""
    return episode["judged"] is not None and episode["judged"]["invalid"] is None


def count_scored(totals: Mapping[str, Any]) -> int:
    """How many of the episodes a report's ``totals`` count were scored: judged and not marked invalid."""
    return totals["judged"] - totals["invalid"]


def split_prompt(messages: Sequence[Mapping[str, Any]]) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """An episode's ``messages`` as the prompt it opens with, those before its first assistant turn, the system prompt,
    if any, and the task, and the turns after it."""
    prompt = list(itertools.takewhile(lambda message: message.get("role") != "assistant", messages))
    return prompt, list(messages[len(prompt) :])


def sorted_groups(runs: Iterable[Mapping[str, Any]]) -> list[str]:
    """The groups any of ``runs``, each as a comparison gives it, reports, in sorted order."""
    return sorted({group for run in runs for group in run["by_group"]})


def has_other_commits(runs: Iterable[Mapping[str, Any]]) -> bool:
    """Whether ``runs``, each as a comparison gives it, ran from more than one commit."""
    return len({run["commit"] for run in runs}) > 1
