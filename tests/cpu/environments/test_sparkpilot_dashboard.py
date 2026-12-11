#!/usr/bin/env python
"""The SparkPilot dashboard: importing it loads only the standard library and the readers it shares with compare_runs.
Its view derives each run's change, each row's task, each episode's state and turns, each cell and the rows each filter
keeps, listing runs in the comparison's order; its page holds that view less each run's directory as data that reads
back unchanged whatever text it holds. Its script runs alone, reads facts only to show them, takes the task, turns and
commit whole, writes data only as text and names nothing on the network."""

import base64
import copy
import hashlib
import json
import re
from html.parser import HTMLParser

import pytest

from scripts.environments.sparkpilot import dashboard
from scripts.environments.sparkpilot.dashboard import build_dashboard, build_dashboard_data
from tests.common.import_probe import probe_imports

MODULE = "scripts.environments.sparkpilot.dashboard"
SHARED_READERS = "scripts.environments.sparkpilot.run_facts"
TEMPLATE = dashboard._TEMPLATE.read_text(encoding="utf-8")
PLACEHOLDER = dashboard._DATA_PLACEHOLDER
DATA_ELEMENT = {"type": "application/json", "id": "sparkpilot-data"}
# A name only a run's directory holds, which the page must not publish.
DIRECTORY = "run-directory-only-the-comparison-names"
# Text that would end a script element, open a comment or markup, start a character reference or end a JavaScript
# line if written raw, and a lone surrogate, which UTF-8 cannot encode.
HOSTILE = "</script><script>alert(1)</script> <!-- <b> & \u2028 \u2029 \ud800"
# The calls that parse text as markup or code.
SINKS = re.compile(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\b|\bFunction\(|srcdoc|setHTML")
# What names something on the network: a URL with a scheme or relative to the protocol, an attribute or a style that
# loads one, and the calls that send a request.
NETWORK = re.compile(
    r"(?i)https?:|//[^\s/]|\b(?:src|href|srcset|action|poster)\s*=|url\(|@import|\bfetch\(|XMLHttpRequest|WebSocket"
    r"|EventSource|sendBeacon|\bimport\("
)
# The attributes the page's script sets, none of which loads or runs anything.
SAFE_ATTRIBUTES = {"aria-current", "aria-expanded", "aria-hidden", "aria-label", "aria-live", "aria-pressed", "role"}
# The facts of an episode the script reads, each to show it as recorded: whether a scored episode was fixed, its
# objective and reward, and how many tool calls and Spark runs the episode made.
SHOWN_FACTS = {
    "facts.fixed",
    "facts.judged.objective",
    "facts.judged.reward",
    "facts.tool_calls?.count",
    "facts.spark_runs?.count",
}
# The facts that decide an episode's state and why it was not scored, which the view gives as that state and reason.
STATE_FACTS = re.compile(r"\bjudged\b|\.recorded\b|\binvalid\b|generation_error")
# What reads an object by its keys, in their order, which puts a key that reads as an integer first.
KEYED_READS = re.compile(r"Object\.(?:keys|values|entries)\(([^()]*)\)")
FOR_IN = re.compile(r"for\s*\(\s*(?:const|let|var)\s+\w+\s+in\b")
# The objects the script reads by their keys: none holds a value per run, which the view gives as a list.
KEYED_OBJECTS = {"value", "settings", "info", "run.totals"}
# A system prompt and a task, as an episode opens with them.
PROMPT = [{"role": "system", "content": "You repair Spark jobs."}, {"role": "user", "content": "Fix the job."}]


class _Page(HTMLParser):
    """A page's start tags in order, each its name and attributes, and its script elements, each its attributes and
    its text."""

    def __init__(self, text):
        super().__init__(convert_charrefs=False)
        self.tags = []
        self.scripts = []
        self._script = None
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag == "script":
            self._script = (dict(attrs), [])

    def handle_data(self, data):
        if self._script is not None:
            self._script[1].append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self._script is not None:
            attrs, parts = self._script
            self.scripts.append((attrs, "".join(parts)))
            self._script = None


# The template's code: the second of its two script elements, after the data's.
CODE = _Page(TEMPLATE).scripts[1][1]


def _policy(code):
    """The content security policy that runs ``code``, as the browser hashes it, and loads nothing else."""
    digest = base64.b64encode(hashlib.sha256(code.encode("utf-8")).digest()).decode("ascii")
    return (
        f"default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; base-uri 'none'; "
        f"form-action 'none'"
    )


def _is_policy(tag, attrs):
    """Whether a start tag, by its name and attributes, sets a content security policy."""
    return tag == "meta" and attrs.get("http-equiv", "").lower() == "content-security-policy"


def _network_references(template):
    """What in ``template`` names something on the network, read without the content of its policies, since a script's
    hash may hold "//"."""
    text = template
    for tag, attrs in _Page(template).tags:
        if _is_policy(tag, attrs):
            text = text.replace(attrs["content"], "")
    return NETWORK.findall(text)


def _totals(episodes=4, judged=4, invalid=0, fixed=1, mean_objective=0.25):
    """Totals as acceptance.py reports them over a run or one of its groups, those the view reads."""
    return {
        "episodes": episodes,
        "judged": judged,
        "invalid": invalid,
        "fixed": fixed,
        "mean_objective": mean_objective,
    }


def _comparison(labels):
    """A comparison as build_comparison returns it, of runs by ``labels``, the first the reference, each served from
    one commit and reporting the one group agg_skew."""
    versus = {"better": 0, "same": 2, "worse": 0, "unscored": 0, "better_ids": [], "worse_ids": [], "unscored_ids": []}
    return {
        "reference": labels[0],
        "environment": {
            "env_type": "sparkpilot",
            "max_turns": 10,
            "num_samples": 2,
            "env_kwargs": {"backend": "live"},
        },
        "rows": {"ids": 2, "episodes_per_run": 4},
        "runs": {
            label: {
                "directory": f"/scratch/{DIRECTORY}/{index}",
                "commit": "0123456789abcdef0123456789abcdef01234567",
                "model_volume": None,
                "chat_template": None,
                "policy": "served",
                "model": f"org/model-{index}",
                "sampling": {"backend": "vllm", "temperature": 0.7},
                "totals": _totals(),
                "by_group": {"agg_skew": _totals()},
                "versus_reference": None if index == 0 else dict(versus),
            }
            for index, label in enumerate(labels)
        },
    }


def _judged(objective=0.5, reward=0.5, *, invalid=None):
    """An episode's grade as the report gives it, ``invalid`` naming why the environment marked it invalid."""
    return {
        "completed": True,
        "invalid": invalid,
        "reward": reward,
        "objective": objective,
        "final_status": "SUCCEEDED",
        "final_correct": True,
    }


def _pair(
    row_id,
    sample,
    *,
    group="agg_skew",
    text="Reran the job.",
    recorded=True,
    generation_error=None,
    judged=None,
    fixed=False,
):
    """An episode as the command pairs it: its facts from the run's report, ``judged`` None for one left unjudged, and
    its line of the run's trajectories, a recorded one's holding its messages, ``text`` its reply, and its info."""
    facts = {
        "id": row_id,
        "group": group,
        "sample_index": sample,
        "recorded": recorded,
        "generation_error": generation_error,
        "fixed": fixed,
        "judged": judged,
    }
    line = {"type": "episode", "id": row_id, "group": group, "sample_index": sample}
    if recorded:
        line["messages"] = [
            {"role": "user", "content": f"Fix the job of row {row_id}."},
            {"role": "assistant", "content": text},
        ]
        line["info"] = {"spark_outcome": {"final_status": text}}
    return facts, line


def _data_element(page):
    """The text of the page's data element, which with the template's code must be the page's only script elements."""
    scripts = _Page(page).scripts
    assert [attrs for attrs, _ in scripts] == [DATA_ELEMENT, {}], [attrs for attrs, _ in scripts]
    assert scripts[1][1] == CODE, "the page's second script element is not the template's code"
    return scripts[0][1]


def test_importing_the_dashboard_loads_only_the_standard_library_and_the_readers_it_shares_with_the_comparison():
    loaded = probe_imports(MODULE)
    package = {"scripts", "scripts.environments", "scripts.environments.sparkpilot"}
    assert set(loaded) == package | {MODULE, SHARED_READERS}, loaded


def test_rows_keep_the_reference_runs_order_and_each_runs_samples_their_sample_index_order():
    """The reference plays row b first; the other run lists its samples out of order and left one unrecorded, and
    the episodes come in another order of runs than the comparison's."""
    comparison = _comparison(["base", "sft"])
    unrecorded = _pair("b", 1, recorded=False)
    episodes = {
        "sft": [_pair("a", 1, group="collect_big"), _pair("a", 0, group="collect_big"), unrecorded, _pair("b", 0)],
        "base": [_pair("b", 0), _pair("b", 1), _pair("a", 0, group="collect_big"), _pair("a", 1, group="collect_big")],
    }
    rows = build_dashboard_data(comparison, episodes)["rows"]
    assert [(row["id"], row["group"]) for row in rows] == [("b", "agg_skew"), ("a", "collect_big")]
    for row in rows:
        assert [
            [(each["facts"]["id"], each["facts"]["sample_index"]) for each in played] for played in row["episodes"]
        ] == [[(row["id"], 0), (row["id"], 1)]] * 2
    facts, _ = unrecorded
    assert rows[0]["episodes"][1][1] == {
        "state": "not recorded",
        "reason": None,
        "facts": facts,
        "turns": None,
        "info": None,
    }
    facts, line = episodes["sft"][0]
    assert rows[1]["episodes"][1][1] == {
        "state": "not judged",
        "reason": None,
        "facts": facts,
        "turns": line["messages"][1:],
        "info": line["info"],
    }


def test_a_rows_task_is_the_prompt_its_first_recorded_episode_opens_with_and_each_episode_holds_its_turns_past_it():
    """Row a: each sample opens with a system prompt of its own, then the task; the reference left its first sample
    unrecorded, so by run and then by sample the task is that of the reference's second. Each recorded episode holds
    the messages past its prompt: a reply calling a tool, the tool's output and a last reply. Row b: no run recorded
    it, so it has no task and its episodes no turns. Row c: only the second run recorded it, so its task is that run's
    prompt."""
    turns = [
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "rerun", "arguments": "{}"}}]},
        {"role": "tool", "name": "rerun", "content": "SUCCEEDED"},
        {"role": "assistant", "content": "Reran the job."},
    ]

    def prompt(sample):
        return [{"role": "system", "content": f"The system prompt of sample {sample}."}, PROMPT[1]]

    def recorded(row_id, sample):
        facts, line = _pair(row_id, sample)
        return facts, {**line, "messages": [*prompt(sample), *turns]}

    episodes = {
        "base": [
            _pair("a", 0, recorded=False),
            recorded("a", 1),
            recorded("a", 2),
            _pair("b", 0, recorded=False),
            _pair("c", 0, recorded=False),
            _pair("c", 1, recorded=False),
        ],
        "sft": [
            recorded("a", 0),
            recorded("a", 1),
            recorded("a", 2),
            _pair("b", 0, recorded=False),
            _pair("c", 0, recorded=False),
            recorded("c", 1),
        ],
    }
    a, b, c = build_dashboard_data(_comparison(["base", "sft"]), episodes)["rows"]
    assert a["task"] == prompt(1)
    assert [[each["turns"] for each in played] for played in a["episodes"]] == [[None, turns, turns], [turns] * 3]
    assert b["task"] is None
    assert [[each["turns"] for each in played] for played in b["episodes"]] == [[None], [None]]
    assert c["task"] == prompt(1)
    assert [[each["turns"] for each in played] for played in c["episodes"]] == [[None, None], [None, turns]]


def test_an_episode_with_no_assistant_turn_holds_no_turns_and_its_messages_are_the_task():
    facts, line = _pair("a", 0)
    line = {**line, "messages": PROMPT}
    (row,) = build_dashboard_data(_comparison(["base", "sft"]), {"base": [(facts, line)], "sft": [(facts, line)]})[
        "rows"
    ]
    assert (row["task"], row["episodes"][0][0]["turns"]) == (PROMPT, [])


def test_every_list_of_a_value_per_run_follows_the_comparisons_order_though_the_labels_read_as_integers():
    """A script reads an object's integer-like keys first, 2 before 9 before 10, and the view lists each run's value
    in the comparison's order instead."""
    labels = ["10", "9", "2"]
    means = [0.25, 0.5, 0.125]
    comparison = _comparison(labels)
    for run, mean in zip(comparison["runs"].values(), means, strict=True):
        run["totals"]["mean_objective"] = run["by_group"]["agg_skew"]["mean_objective"] = mean
    episodes = {
        label: [_pair("a", 0, judged=_judged(mean), text=f"{label} reran the job.")]
        for label, mean in zip(labels, means, strict=True)
    }
    data = build_dashboard_data(comparison, episodes)
    assert data["labels"] == labels
    assert [score["mean_objective"] for score in data["totals"]] == means
    assert data["changes"] == [None, 0.25, -0.125]
    assert [score["mean_objective"] for score in data["jobs"][0]["cells"]] == means
    (row,) = data["rows"]
    assert [cell["mean_objective"] for cell in row["cells"]] == means
    assert [played[0]["turns"][-1]["content"] for played in row["episodes"]] == [
        f"{label} reran the job." for label in labels
    ]
    assert json.loads(_data_element(build_dashboard(comparison, episodes)))["labels"] == labels


@pytest.mark.parametrize(
    ("means", "changes"),
    [
        ([0.25, 0.5, 0.125], [None, 0.25, -0.125]),
        ([0.0, 0.0625], [None, 0.063]),
        ([0.0, 0.0045], [None, 0.004]),
        ([0.0006, 0.0004], [None, -0.001]),
        ([None, 0.5], [None, None]),
        ([0.5, None], [None, None]),
    ],
    ids=["sign", "half up", "below a tie", "of the means shown", "no reference mean", "no mean"],
)
def test_each_runs_change_is_its_mean_objective_less_the_references_each_at_the_decimals_the_page_shows(
    means, changes
):
    """Each mean is taken at three decimals as the page shows it: the double's exact value, half up. 0.0625 is a tie,
    which Python's round makes 0.062; 0.0045 is stored just below one, so it shows as 0.004 where its shortest text,
    0.0045, would round to 0.005. A run's change is then the difference of the means it shows, so 0.0006 and 0.0004
    shown as 0.001 and 0.000 differ by 0.001. The reference has none, nor has a run where either mean is missing."""
    labels = ["base", "sft", "rules"][: len(means)]
    comparison = _comparison(labels)
    for run, mean in zip(comparison["runs"].values(), means, strict=True):
        run["totals"]["mean_objective"] = mean
    episodes = {label: [_pair("a", 0)] for label in labels}
    assert build_dashboard_data(comparison, episodes)["changes"] == changes


def test_each_runs_totals_count_as_scored_the_episodes_judged_and_not_marked_invalid():
    comparison = _comparison(["base", "sft"])
    comparison["runs"]["sft"]["totals"] = {
        "episodes": 300,
        "unrecorded": 4,
        "generation_errors": 6,
        "judged": 290,
        "invalid": 26,
        "fixed": 3,
        "mean_objective": 0.1,
    }
    episodes = {label: [_pair("a", 0)] for label in comparison["runs"]}
    assert build_dashboard_data(comparison, episodes)["totals"] == [
        {"episodes": 4, "scored": 4, "fixed": 1, "mean_objective": 0.25},
        {"episodes": 300, "scored": 264, "fixed": 3, "mean_objective": 0.1},
    ]


def test_jobs_are_every_group_a_run_reports_in_sorted_order_with_each_runs_score_of_it_or_none():
    comparison = _comparison(["base", "sft"])
    comparison["runs"]["base"]["by_group"] = {
        "shuffle_spill": _totals(episodes=2, judged=2, invalid=1, fixed=0, mean_objective=0.0),
        "agg_skew": _totals(episodes=2, judged=2, invalid=0, fixed=2, mean_objective=0.75),
    }
    comparison["runs"]["sft"]["by_group"] = {
        "collect_big": _totals(episodes=2, judged=1, invalid=0, fixed=1, mean_objective=0.5),
        "agg_skew": _totals(episodes=2, judged=2, invalid=0, fixed=1, mean_objective=None),
    }
    episodes = {label: [_pair("a", 0)] for label in comparison["runs"]}
    assert build_dashboard_data(comparison, episodes)["jobs"] == [
        {
            "group": "agg_skew",
            "cells": [
                {"episodes": 2, "scored": 2, "fixed": 2, "mean_objective": 0.75},
                {"episodes": 2, "scored": 2, "fixed": 1, "mean_objective": None},
            ],
        },
        {"group": "collect_big", "cells": [None, {"episodes": 2, "scored": 1, "fixed": 1, "mean_objective": 0.5}]},
        {"group": "shuffle_spill", "cells": [{"episodes": 2, "scored": 1, "fixed": 0, "mean_objective": 0.0}, None]},
    ]


def test_a_rows_group_is_named_by_its_text_as_the_jobs_are():
    """acceptance.py keys a report's groups by their text, so a row of the group 3, or of none, is of the job "3" or
    "None"."""
    comparison = _comparison(["base", "sft"])
    for run in comparison["runs"].values():
        run["by_group"] = {"3": _totals(), "None": _totals()}
    episodes = {label: [_pair("a", 0, group=3), _pair("b", 0, group=None)] for label in comparison["runs"]}
    data = build_dashboard_data(comparison, episodes)
    assert [row["group"] for row in data["rows"]] == ["3", "None"]
    assert [job["group"] for job in data["jobs"]] == ["3", "None"]


@pytest.mark.parametrize(
    ("facts", "state", "reason"),
    [
        ({"judged": _judged()}, "scored", None),
        ({"recorded": False, "generation_error": "timed out", "judged": _judged()}, "scored", None),
        (
            {"recorded": False, "generation_error": "timed out", "judged": _judged(invalid="no outcome kept")},
            "not recorded",
            None,
        ),
        (
            {"generation_error": "the server answered 500", "judged": _judged(invalid="no outcome kept")},
            "generation error",
            "the server answered 500",
        ),
        ({"judged": _judged(invalid="no outcome kept")}, "invalid", "no outcome kept"),
        ({}, "not judged", None),
    ],
    ids=[
        "scored",
        "scored though unrecorded",
        "not recorded",
        "generation error before invalid",
        "invalid",
        "not judged",
    ],
)
def test_an_episodes_state_is_the_first_that_applies_with_why_it_was_not_scored(facts, state, reason):
    """Scored when judged and not marked invalid, else not recorded, a generation error, invalid or not judged, the
    first that applies; the error's text or the invalid grade's says why."""
    episodes = {"base": [_pair("a", 0, judged=_judged())], "sft": [_pair("a", 0, **facts)]}
    (shown,) = build_dashboard_data(_comparison(["base", "sft"]), episodes)["rows"][0]["episodes"][1]
    assert (shown["state"], shown["reason"]) == (state, reason)


def test_a_cell_scores_a_runs_samples_of_its_row_and_names_each_state_that_left_one_unscored_once():
    """Six samples, listed out of order: two scored, one fixed, then invalid, a generation error, invalid again and
    unrecorded, in sample order. The invalid ones are graded objective 0, which the mean leaves out."""
    played = [
        _pair("a", 5, recorded=False),
        _pair("a", 0, judged=_judged(0.75), fixed=True),
        _pair("a", 1, judged=_judged(0.0, invalid="no outcome kept")),
        _pair("a", 2, generation_error="timed out"),
        _pair("a", 3, judged=_judged(0.25)),
        _pair("a", 4, judged=_judged(0.0, invalid="no outcome kept")),
    ]
    (row,) = build_dashboard_data(_comparison(["base", "sft"]), {"base": played, "sft": played})["rows"]
    assert row["cells"][0] == {
        "episodes": 6,
        "scored": 2,
        "fixed": 1,
        "mean_objective": 0.5,
        "lost": ["invalid", "generation error", "not recorded"],
        "paid": [],
    }


@pytest.mark.parametrize(
    "played",
    [
        [_pair("a", 0, judged=_judged(0.5)), _pair("a", 1, judged=_judged(None))],
        [_pair("a", 0, judged=_judged(0.5, invalid="no outcome kept")), _pair("a", 1)],
    ],
    ids=["a scored sample with no objective", "no sample scored"],
)
def test_a_cells_mean_objective_is_none_when_a_scored_sample_holds_none_or_no_sample_was_scored(played):
    (row,) = build_dashboard_data(_comparison(["base", "sft"]), {"base": played, "sft": played})["rows"]
    assert row["cells"][0]["mean_objective"] is None


def test_a_cell_pays_the_rewards_above_0_of_its_scored_samples_at_an_objective_of_exactly_0():
    """Only the first sample counts: the others hold no objective, which is missing data rather than an objective of
    0, are graded above 0 or marked invalid, or are rewarded 0 or less."""
    paid = [
        _pair("a", 0, judged=_judged(0.0, 0.15)),
        _pair("a", 1, judged=_judged(None, 0.2)),
        _pair("a", 2, judged=_judged(0.5, 0.6), fixed=True),
        _pair("a", 3, judged=_judged(0.0, 0.3, invalid="no outcome kept")),
        _pair("a", 4, judged=_judged(0.0, 0.0)),
        _pair("a", 5, judged=_judged(0.0, -0.1)),
    ]
    unpaid = [_pair("a", sample, judged=_judged(0.5, 0.6)) for sample in range(6)]
    comparison = _comparison(["base", "sft"])
    (row,) = build_dashboard_data(comparison, {"base": unpaid, "sft": paid})["rows"]
    assert ([cell["paid"] for cell in row["cells"]], row["paid"]) == ([[], [0.15]], True)
    (row,) = build_dashboard_data(comparison, {"base": unpaid, "sft": paid[1:]})["rows"]
    assert ([cell["paid"] for cell in row["cells"]], row["paid"]) == ([[], []], False)


def test_a_row_differs_in_fixed_when_the_runs_fixed_unequally_many_of_its_samples_whatever_else_differs():
    """Row a: one run fixes both samples where the others fix one. Row b: each fixes one, not the same one. Row c:
    each fixes both, at other objectives. Row d: the third run alone fixes both."""
    first = [
        *[_pair("a", 0, judged=_judged(0.9), fixed=True), _pair("a", 1, judged=_judged(0.0))],
        *[_pair("b", 0, judged=_judged(0.9), fixed=True), _pair("b", 1, judged=_judged(0.0))],
        *[_pair("c", 0, judged=_judged(0.9), fixed=True), _pair("c", 1, judged=_judged(0.9), fixed=True)],
        *[_pair("d", 0, judged=_judged(0.9), fixed=True), _pair("d", 1, judged=_judged(0.0))],
    ]
    second = [
        *[_pair("a", 0, judged=_judged(0.9), fixed=True), _pair("a", 1, judged=_judged(0.8), fixed=True)],
        *[_pair("b", 0, judged=_judged(0.0)), _pair("b", 1, judged=_judged(0.6), fixed=True)],
        *[_pair("c", 0, judged=_judged(0.6), fixed=True), _pair("c", 1, judged=_judged(0.55), fixed=True)],
        *[_pair("d", 0, judged=_judged(0.9), fixed=True), _pair("d", 1, judged=_judged(0.0))],
    ]
    third = [
        *first[:6],
        _pair("d", 0, judged=_judged(0.9), fixed=True),
        _pair("d", 1, judged=_judged(0.7), fixed=True),
    ]
    episodes = {"base": first, "sft": second, "rules": third}
    rows = build_dashboard_data(_comparison(["base", "sft", "rules"]), episodes)["rows"]
    assert [(row["id"], row["fixed_differs"]) for row in rows] == [
        ("a", True),
        ("b", False),
        ("c", False),
        ("d", True),
    ]


def test_the_view_says_whether_the_runs_ran_from_other_commits_and_gives_the_sampling_of_the_served_runs():
    """A scripted run samples nothing, and the served runs share their sampling."""
    comparison = _comparison(["rules", "base", "sft"])
    comparison["runs"]["rules"].update(policy="scripted:rules", model=None, sampling=None)
    episodes = {label: [_pair("a", 0)] for label in comparison["runs"]}
    data = build_dashboard_data(comparison, episodes)
    assert (data["commits_differ"], data["sampling"]) == (False, {"backend": "vllm", "temperature": 0.7})
    comparison["runs"]["sft"]["commit"] = "fedcba9876543210fedcba9876543210fedcba98"
    for label in ("base", "sft"):
        comparison["runs"][label].update(policy="scripted:rerun", model=None, sampling=None)
    data = build_dashboard_data(comparison, episodes)
    assert (data["commits_differ"], data["sampling"]) == (True, None)


def test_the_page_holds_the_comparison_less_each_runs_directory_and_leaves_the_comparison_unchanged():
    comparison = _comparison(["base", "sft", "rules"])
    given = copy.deepcopy(comparison)
    episodes = {label: [_pair("a", 0)] for label in comparison["runs"]}
    page = build_dashboard(comparison, episodes)
    assert comparison == given
    expected = copy.deepcopy(given)
    for run in expected["runs"].values():
        del run["directory"]
    held = json.loads(_data_element(page))["comparison"]
    assert held == expected
    assert list(held["runs"]) == ["base", "sft", "rules"]
    assert DIRECTORY not in page


def test_any_text_the_runs_hold_reads_back_unchanged_and_never_ends_the_data_element():
    """A run's label, a row id and its group, a reply, a recorded outcome and a generation error all hold the hostile
    text."""
    label = f"sft{HOSTILE}"
    comparison = _comparison(["base", label])
    episodes = {
        run: [_pair(f"a{HOSTILE}", 0, group=f"g{HOSTILE}", text=HOSTILE, generation_error=HOSTILE)]
        for run in ("base", label)
    }
    page = build_dashboard(comparison, episodes)
    page.encode("utf-8")
    text = _data_element(page)
    data = json.loads(text)
    assert data == build_dashboard_data(comparison, episodes)
    assert data["rows"][0]["episodes"][1][0]["reason"] == HOSTILE
    assert not set(text) & set("<>&\u2028\u2029"), "the data holds a character it was to escape"
    assert page == TEMPLATE.replace(PLACEHOLDER, text)


def test_a_number_json_cannot_write_is_refused():
    comparison = _comparison(["base", "sft"])
    comparison["runs"]["sft"]["totals"]["mean_objective"] = float("nan")
    with pytest.raises(ValueError, match="not JSON compliant"):
        build_dashboard(comparison, {"base": [_pair("a", 0)], "sft": [_pair("a", 0)]})


@pytest.mark.parametrize("copies", [0, 2])
def test_a_template_that_does_not_hold_the_placeholder_once_is_refused(tmp_path, monkeypatch, copies):
    template = tmp_path / "dashboard.html"
    template.write_text(TEMPLATE.replace(PLACEHOLDER, PLACEHOLDER * copies), encoding="utf-8")
    monkeypatch.setattr(dashboard, "_TEMPLATE", template)
    with pytest.raises(ValueError, match=f"holds {PLACEHOLDER} {copies} times, and the data replaces it once"):
        build_dashboard(_comparison(["base", "sft"]), {"base": [_pair("a", 0)], "sft": [_pair("a", 0)]})


def test_the_template_holds_the_placeholder_once_as_the_whole_text_of_the_element_its_script_reads():
    assert TEMPLATE.count(PLACEHOLDER) == 1
    assert _data_element(TEMPLATE) == PLACEHOLDER
    assert f'document.getElementById("{DATA_ELEMENT["id"]}").textContent' in CODE


def test_the_template_runs_only_its_own_script_and_forbids_every_other_load_before_its_style_or_script():
    """Its policy names the hash of its code as the browser reads it, each line ending in LF however the file is
    checked out."""
    tags = _Page(TEMPLATE).tags
    policies = [index for index, (tag, attrs) in enumerate(tags) if _is_policy(tag, attrs)]
    policy = _policy(CODE)
    assert [tags[index][1]["content"] for index in policies] == [policy], f"set the template's policy to: {policy}"
    names = [tag for tag, _ in tags]
    assert policies[0] < min(names.index("style"), names.index("script"))


def test_the_templates_script_lays_the_runs_out_in_the_order_the_view_lists_them():
    assert "const labels = data.labels;" in CODE
    keyed = set(KEYED_READS.findall(CODE))
    assert keyed <= KEYED_OBJECTS, f"the script reads {keyed - KEYED_OBJECTS} by their keys: index a list of the view"
    assert not FOR_IN.findall(CODE)


def test_the_templates_script_reads_an_episodes_facts_only_to_show_them():
    """The view gives each episode's state and why it was not scored, so the script reads none of the facts that decide
    them."""
    assert set(re.findall(r"\bfacts\??\.[\w?.]*\w", CODE)) == SHOWN_FACTS
    assert not STATE_FACTS.findall(re.sub(r"\bfacts\.judged\.(?:objective|reward)\b", "", CODE))


def test_the_templates_script_takes_each_rows_task_each_episodes_turns_and_each_runs_commit_whole_from_the_view():
    """It reads no episode's messages, so it splits none into a prompt and turns, and shortens no commit."""
    assert "taskBlock(row.task)" in CODE
    assert "transcript(episode.turns)" in CODE
    assert not re.findall(r"\.messages\b", CODE)
    assert not re.findall(r"\bcommit\b[^;\n]*\.(?:slice|substring|substr)\(", CODE)


def test_the_templates_script_writes_data_only_as_text_and_the_template_names_nothing_on_the_network():
    assert not SINKS.findall(CODE)
    set_attributes = re.findall(r'setAttribute\("([^"]+)"', CODE)
    assert CODE.count("setAttribute(") == len(set_attributes), "an attribute the script sets is named by no literal"
    assert set(set_attributes) == SAFE_ATTRIBUTES, set(set_attributes) ^ SAFE_ATTRIBUTES
    assert not _network_references(TEMPLATE)


@pytest.mark.parametrize(
    ("anchor", "url", "found"),
    [
        ("const labels = data.labels;", '\nconst mirror = "//cdn.example/runs.json";', ["//c"]),
        ("<style>", "\n.mirror { background: url(//cdn.example/x.png); }", ["url(", "//c"]),
        ("<body>", '\n<img src="//cdn.example/x.png" alt="">', ["src=", "//c"]),
        ("<head>", '\n<meta http-equiv="refresh" content="0; url=//cdn.example/">', ["//c"]),
    ],
    ids=["script", "style", "body", "head"],
)
def test_a_policy_hash_holding_two_slashes_names_nothing_on_the_network_and_a_url_relative_to_the_protocol_does(
    anchor, url, found
):
    """The URL sits after ``anchor``: in the script, in the style, in the body or in a meta of the head."""
    slashed = re.sub(r"(?<=sha256-)[A-Za-z0-9+/]{43}=", "lS//0FdU" + "A" * 35 + "=", TEMPLATE)
    assert NETWORK.findall(slashed) == ["//0"], "the pattern alone reads the hash as a URL"
    assert not _network_references(slashed)
    assert slashed.count(anchor) == 1
    assert _network_references(slashed.replace(anchor, anchor + url)) == found


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
