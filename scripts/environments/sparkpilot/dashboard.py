"""The dashboard of SparkPilot runs side by side: the view of a comparison and of its runs' episodes, which holds each
run's scores, each episode's state and each row's filter flags, and the page, the template ``dashboard.html`` beside
this module with that view in it as data. The template's script formats and lays out the view and loads nothing from
the network."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from scripts.environments.sparkpilot.run_facts import (
    count_scored,
    has_other_commits,
    is_scored,
    sorted_groups,
    split_prompt,
)

# The page's markup, style and script.
_TEMPLATE = Path(__file__).with_suffix(".html")
# The template's text that the data replaces: the whole text of the script element the page reads the data from.
_DATA_PLACEHOLDER = "__SPARKPILOT_DASHBOARD_DATA__"
# What the data writes as JSON escapes: "<", which could end the data's element or open a comment in it; ">", "&",
# U+2028 and U+2029, inert there, so that the data stays inert wherever it is pasted; and lone surrogates, which UTF-8
# cannot encode.
_UNSAFE_CHARACTERS = re.compile("[<>&\u2028\u2029\ud800-\udfff]")

# A run's episodes in its file's order, each its facts from the run's report and its line of the run's trajectories.
RunEpisodes = Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]


def _is_number(value: Any) -> bool:
    """Whether ``value`` is a finite number, a JSON true or false aside."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _score(totals: Mapping[str, Any]) -> dict[str, Any]:
    """A report's totals as the page shows them: the episodes, how many were scored, how many fixed, and the mean
    objective of those scored."""
    return {
        "episodes": totals["episodes"],
        "scored": count_scored(totals),
        "fixed": totals["fixed"],
        "mean_objective": totals["mean_objective"],
    }


def _shown(value: float) -> Decimal:
    """``value`` at the three decimals the page shows, rounded as Number.prototype.toFixed rounds: the double's exact
    value, half up."""
    return Decimal(value).quantize(Decimal("0.001"), ROUND_HALF_UP)


def _episode(facts: Mapping[str, Any], line: Mapping[str, Any]) -> dict[str, Any]:
    """An episode as the page shows it: its state, scored when ``is_scored``, else the first of not recorded,
    generation error, invalid and not judged that applies; the text of why it was not scored, the generation error's
    or the invalid grade's, None for the other states; its facts; its line's messages past the prompt, as
    ``split_prompt`` splits them, as its turns; and its line's info. Its turns and info are None where the line holds
    none."""
    judged = facts["judged"]
    if is_scored(facts):
        state = "scored"
    elif not facts["recorded"]:
        state = "not recorded"
    elif facts.get("generation_error") is not None:
        state = "generation error"
    elif judged is not None:
        state = "invalid"
    else:
        state = "not judged"
    reasons = {"generation error": facts.get("generation_error"), "invalid": (judged or {}).get("invalid")}
    messages = line.get("messages")
    return {
        "state": state,
        "reason": reasons.get(state),
        "facts": facts,
        "turns": None if messages is None else split_prompt(messages)[1],
        "info": line.get("info"),
    }


def _cell(played: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A run's cell of a row, from its episodes of the row in sample order: how many there are, were scored and were
    fixed; the mean objective of those scored, None when none was or one holds no number; the states of those not
    scored, each once, in sample order; and the rewards above 0 of those scored at an objective of exactly 0."""
    scored = [episode["facts"]["judged"] for episode in played if episode["state"] == "scored"]
    objectives = [judged["objective"] for judged in scored]
    return {
        "episodes": len(played),
        "scored": len(scored),
        "fixed": sum(episode["facts"]["fixed"] for episode in played),
        "mean_objective": sum(objectives) / len(objectives)
        if objectives and all(map(_is_number, objectives))
        else None,
        "lost": list(dict.fromkeys(episode["state"] for episode in played if episode["state"] != "scored")),
        "paid": [
            judged["reward"]
            for judged in scored
            if _is_number(judged["objective"])
            and judged["objective"] == 0
            and _is_number(judged["reward"])
            and judged["reward"] > 0
        ],
    }


def build_dashboard_data(comparison: Mapping[str, Any], episodes: Mapping[str, RunEpisodes]) -> dict[str, Any]:
    """The view the page embeds of ``comparison``, as ``build_comparison`` returns it, and of ``episodes``, each run's
    by its label, of runs ``reject_incomparable_runs`` passed, so that every run played the reference run's rows and
    samples, each with the same prompt, and no other. Every list with an entry per run follows ``labels``, the runs in
    the comparison's order, the reference first, since a script orders an object's integer-like keys first. The view
    holds:

    - ``comparison``, less each run's directory;
    - ``labels``; ``commits_differ``, whether the runs ran from more than one commit; ``sampling``, the sampling
      settings the served runs share, None when none was served;
    - ``totals``, each run's score over its episodes, a score being its episodes, how many were scored, judged and not
      marked invalid, how many fixed, and their mean objective;
    - ``changes``, each run's mean objective less the reference's, each first taken at the three decimals the page
      shows, None for the reference and where either is None;
    - ``jobs``, each group any run reports, in sorted order, with each run's score of it, None where it reports none;
    - ``rows``, one per row id in the reference run's order: its id; its group, named as the reports name it; its
      task, the prompt of the first of its episodes, by run and then by sample, that recorded messages, None when none
      did; each run's episodes of it in sample_index order, as ``_episode`` gives them; each run's cell of it, as
      ``_cell`` gives it; ``fixed_differs``, whether the runs fixed unequally many of its samples; and ``paid``,
      whether a cell holds a reward above 0 at an objective of exactly 0."""
    runs = comparison["runs"]
    labels = list(runs)
    played: dict[Any, dict[str, Any]] = {}
    for facts, _ in episodes[comparison["reference"]]:
        played.setdefault(facts["id"], {"group": facts["group"], "task": None, "episodes": [[] for _ in labels]})
    for position, label in enumerate(labels):
        for facts, line in sorted(episodes[label], key=lambda pair: pair[0]["sample_index"]):
            row = played[facts["id"]]
            if row["task"] is None and line.get("messages") is not None:
                row["task"] = split_prompt(line["messages"])[0]
            row["episodes"][position].append(_episode(facts, line))
    rows = []
    for row_id, row in played.items():
        cells = [_cell(each) for each in row["episodes"]]
        rows.append(
            {
                "id": row_id,
                "group": str(row["group"]),
                "task": row["task"],
                "episodes": row["episodes"],
                "cells": cells,
                "fixed_differs": len({cell["fixed"] for cell in cells}) > 1,
                "paid": any(cell["paid"] for cell in cells),
            }
        )
    base = runs[comparison["reference"]]["totals"]["mean_objective"]
    changes = [
        float(_shown(run["totals"]["mean_objective"]) - _shown(base))
        if label != comparison["reference"] and _is_number(base) and _is_number(run["totals"]["mean_objective"])
        else None
        for label, run in runs.items()
    ]
    return {
        "comparison": {
            **comparison,
            "runs": {
                label: {key: value for key, value in run.items() if key != "directory"} for label, run in runs.items()
            },
        },
        "labels": labels,
        "commits_differ": has_other_commits(runs.values()),
        "sampling": next((run["sampling"] for run in runs.values() if run["sampling"] is not None), None),
        "totals": [_score(run["totals"]) for run in runs.values()],
        "changes": changes,
        "jobs": [
            {
                "group": group,
                "cells": [
                    _score(run["by_group"][group]) if group in run["by_group"] else None for run in runs.values()
                ],
            }
            for group in sorted_groups(runs.values())
        ],
        "rows": rows,
    }


def build_dashboard(comparison: Mapping[str, Any], episodes: Mapping[str, RunEpisodes]) -> str:
    """The page: its template with ``build_dashboard_data`` of ``comparison`` and ``episodes`` in it as JSON, every
    character of ``_UNSAFE_CHARACTERS`` written as a JSON escape. Raises ValueError when the template does not hold the
    data's placeholder exactly once, and when the data holds a float JSON cannot, NaN or an infinity."""
    template = _TEMPLATE.read_text(encoding="utf-8")
    if (count := template.count(_DATA_PLACEHOLDER)) != 1:
        raise ValueError(
            f"the page template {_TEMPLATE.name} holds {_DATA_PLACEHOLDER} {count} times, and the data replaces it "
            f"once: keep it once, as the whole text of the script element the page reads its data from"
        )
    data = json.dumps(
        build_dashboard_data(comparison, episodes), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return template.replace(
        _DATA_PLACEHOLDER, _UNSAFE_CHARACTERS.sub(lambda match: f"\\u{ord(match.group()):04x}", data)
    )
