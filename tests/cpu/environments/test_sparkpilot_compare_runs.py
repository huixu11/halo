#!/usr/bin/env python
"""The SparkPilot run comparison, which loads no Halo or Modal module: runs side by side, each report unchanged, each
run's rows and start cells weighed against the first run's, the cells under an exact sign test, written as JSON and as a
page only to new files. A run directory it cannot read, a row id that opens with no start cell, or runs that played from
another commit, environment, sampling, server command, rows or prompts are refused naming the runs and what differs."""

import json
import re
import shlex
from pathlib import Path

import pytest

from scripts.environments.sparkpilot import compare_runs, dashboard
from scripts.environments.sparkpilot.compare_runs import (
    build_comparison,
    format_comparison,
    read_run,
    reject_incomparable_runs,
)
from scripts.environments.sparkpilot.dashboard import build_dashboard, build_dashboard_data
from scripts.environments.sparkpilot.episode_run import (
    ACCEPTANCE_SCRIPT,
    build_serve_command,
    resolve_serve_settings,
)
from tests.common.import_probe import probe_imports

MODULE = "scripts.environments.sparkpilot.compare_runs"
REMEDY = "play the runs again from one --commit with the same launcher flags, those naming the model aside"
COMMITS_REMEDY = (
    "; --allow_different_commits accepts runs of other commits, though nothing then compares the environment's code "
    "they ran"
)
COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"
OTHER_COMMITS_LINE = "the runs ran from other commits: nothing compares the environment's code between them"
TEMPLATE = "jinja-templates/nemotron/nemotron-3.5-lightning.jinja"
TOOLS = [{"type": "function", "function": {"name": "rerun", "description": "Rerun the job.", "parameters": {}}}]
SYSTEM = "You repair Spark jobs."
SAMPLING = {"backend": "vllm", "temperature": 0.7, "top_p": 0.95, "max_tokens": 4096}
CHECKPOINT_MODEL = "sparkpilot-sft/checkpoints/run/checkpoint-5"
REWRITE = (
    f"run {ACCEPTANCE_SCRIPT}, which needs the Halo image, on that run's trajectories.jsonl with --output_path naming "
    f"its report.json"
)
REPLAY = "play the run again in a new directory"
TOTALS = "report.json holds no totals with episodes, judged, invalid, fixed, mean_objective over the run and over each"
EPISODES = "report.json holds no list of episodes, each with its id, group, sample_index, recorded, fixed and judged"
OTHER_EPISODES = f"report.json reports other episodes than trajectories.jsonl holds: {REWRITE}"
# The options naming a new file the command writes the comparison to as well.
FILE_OPTIONS = ["--output_path", "--dashboard_path"]


def _serve_command(model, served_name, *, chat_template=None, extra_args=()):
    return build_serve_command(
        model, served_name, 8000, max_model_len=32768, chat_template=chat_template, extra_args=extra_args
    )


def _served_record(model="org/base", **fields):
    """The run record the launcher leaves for a served run of the Hub model ``model`` with the chat template
    TEMPLATE."""
    return {
        "commit": COMMIT,
        "policy": "served",
        "model": model,
        "model_volume": None,
        "chat_template": TEMPLATE,
        "serve_command": _serve_command(model, model, chat_template="/sparkpilot/chat_template.jinja"),
        "server_exit_code": None,
        "finished": True,
        "acceptance_error": None,
        **fields,
    }


def _scripted_record(**fields):
    return {
        "commit": COMMIT,
        "policy": "scripted",
        "model": None,
        "model_volume": None,
        "chat_template": None,
        "finished": True,
        "acceptance_error": None,
        **fields,
    }


# A checkpoint in a Volume served with its own chat template: only the arguments naming the model differ from the
# record of a Hub model served with TEMPLATE.
CHECKPOINT_RECORD = _served_record(
    "checkpoints/run/checkpoint-5",
    model_volume="sparkpilot-sft",
    chat_template=None,
    serve_command=_serve_command("/model-volume/checkpoints/run/checkpoint-5", CHECKPOINT_MODEL),
)


def _served_meta(model="org/base", **fields):
    """The meta line eval_env.py writes for ``model``, whose rollout config records it as the served name."""
    return {
        "type": "meta",
        "model": model,
        "env_type": "sparkpilot",
        "dataset": "/sparkpilot-run/rows.jsonl",
        "max_turns": 10,
        "rollout": {**SAMPLING, "model_name": model},
        "num_samples": 1,
        "system_prompt": None,
        "tools": TOOLS,
        "env_kwargs": {"backend": "replay"},
        **fields,
    }


def _scripted_meta(**fields):
    return {
        "type": "meta",
        "policy": "scripted",
        "scripted_policy": "rules",
        "env_type": "sparkpilot",
        "dataset": "rows.jsonl",
        "max_turns": 10,
        "num_samples": 1,
        "system_prompt": None,
        "tools": TOOLS,
        "env_kwargs": {"backend": "replay"},
        **fields,
    }


def _row(cell, run="r0", job="agg_skew"):
    """A row's id as a run records it, the row's spark_job_id: its start cell, ``cell`` of ``job``, then ``run``, the
    rest of the starting run's record id and the row's memory budget, if any."""
    return f"{job}|{cell}|{run}"


def _episode(
    cell, fixed, *, run="r0", sample=0, group="agg_skew", objective=0.0, reward=0.0, outcome="scored", recorded=True
):
    """An episode's facts as the report gives them, of the row ``_row`` names by ``cell``, ``run`` and its ``group`` as
    the job, its ``outcome`` scored, marked invalid by the environment, or left unjudged, as a generation error leaves
    it: only a scored episode is ever fixed. A judged one carries its trajectory line's ``reward``; one not
    ``recorded`` has a line with no messages."""
    assert outcome == "scored" or not fixed
    judged = {"invalid": "no outcome kept" if outcome == "invalid" else None, "objective": objective, "reward": reward}
    return {
        "id": _row(cell, run, group),
        "group": group,
        "sample_index": sample,
        "recorded": recorded,
        "fixed": fixed,
        "judged": None if outcome == "unjudged" else judged,
    }


def _totals(episodes):
    """A slice of the totals acceptance.py reports, in its order."""
    judged = [episode["judged"] for episode in episodes if episode["judged"] is not None]
    objectives = [facts["objective"] for facts in judged if facts["invalid"] is None]
    return {
        "episodes": len(episodes),
        "judged": len(judged),
        "invalid": sum(facts["invalid"] is not None for facts in judged),
        "closed_loop": len(objectives),
        "fixed": sum(episode["fixed"] for episode in episodes),
        "mean_objective": None if not objectives or None in objectives else sum(objectives) / len(objectives),
    }


def _report(episodes):
    groups = sorted({episode["group"] for episode in episodes})
    return {
        "env_kwargs": {"backend": "replay"},
        "totals": _totals(episodes),
        "by_group": {group: _totals([each for each in episodes if each["group"] == group]) for group in groups},
        "episodes": episodes,
    }


def _write_run(directory, episodes, *, meta=None, record=None, prompts=None, systems=None):
    """A run directory as the launcher leaves it: its run record, the report on ``episodes`` and their trajectories,
    each judged episode's line carrying the reward its report gives, and each recorded one's messages the system prompt
    ``systems`` gives for its row, if any, then its task, its own unless ``prompts`` gives another, and the run's own
    reply."""
    lines = [_served_meta() if meta is None else meta]
    for index, episode in enumerate(episodes):
        line = {key: episode[key] for key in ("id", "group", "sample_index")} | {"type": "episode", "index": index}
        if episode["judged"] is not None:
            line["reward"] = episode["judged"]["reward"]
        if episode["recorded"]:
            system = (systems or {}).get(episode["id"])
            task = (prompts or {}).get(episode["id"], f"Fix the job of row {episode['id']}.")
            reply = f"{directory.name} reran row {episode['id']}."
            line["messages"] = [
                *([] if system is None else [{"role": "system", "content": system}]),
                {"role": "user", "content": task},
                {"role": "assistant", "content": reply},
            ]
        lines.append(line)
    directory.mkdir(parents=True)
    (directory / "trajectories.jsonl").write_text("".join(f"{json.dumps(line)}\n" for line in lines), encoding="utf-8")
    (directory / "report.json").write_text(json.dumps(_report(episodes)), encoding="utf-8")
    (directory / "run.json").write_text(json.dumps(_served_record() if record is None else record), encoding="utf-8")
    return directory


BASE = [
    _episode("a", True, objective=0.9),
    _episode("b", False),
    _episode("c", False, group="collect_big"),
]
SFT = [
    _episode("a", True, objective=0.8),
    _episode("b", True, objective=0.7),
    _episode("c", False, group="collect_big"),
]


def _refusal(capsys, *arguments):
    """The error the command exits 2 with on ``arguments``, having printed nothing."""
    with pytest.raises(SystemExit) as exited:
        compare_runs.main(list(arguments))
    assert exited.value.code == 2
    printed, error = capsys.readouterr()
    assert printed == ""
    assert "Traceback" not in error
    return error


def _versus(better=(), same=0, worse=(), unscored=()):
    """The comparison by row, of rows of agg_skew each named by its start cell, as ``_episode`` names them."""
    return {
        "better": len(better),
        "same": same,
        "worse": len(worse),
        "unscored": len(unscored),
        "better_ids": [_row(cell) for cell in better],
        "worse_ids": [_row(cell) for cell in worse],
        "unscored_ids": [_row(cell) for cell in unscored],
    }


def _by_start_cell(better=(), same=0, worse=(), unscored=(), p=1.0):
    """The comparison by start cell, each cell named as <job>|<cell_id>."""
    return {
        "better": len(better),
        "same": same,
        "worse": len(worse),
        "unscored": len(unscored),
        "sign_test_p": p,
        "better_ids": list(better),
        "worse_ids": list(worse),
        "unscored_ids": list(unscored),
    }


def _table(text):
    """The table of a comparison's text, by its rows' names, after the last blank line."""
    lines = text.split("\n\n")[-1].splitlines()
    return {cells[0]: cells[1:] for cells in (re.split(r" {2,}", line.strip()) for line in lines)}


def test_importing_the_command_loads_only_the_standard_library_and_its_own_package():
    loaded = probe_imports(MODULE)
    package = "scripts.environments.sparkpilot"
    assert {MODULE, f"{package}.episode_run", f"{package}.run_facts", f"{package}.dashboard"} <= set(loaded), loaded
    foreign = [name for name in loaded if name != "scripts" and not name.startswith("scripts.")]
    assert not foreign, f"importing {MODULE} loads {foreign}: it runs on a host with no torch and no Modal"


def test_runs_of_the_same_rows_are_compared_with_the_first_and_their_reports_copied_unchanged(tmp_path, capsys):
    """The checkpoint is served under another name than the Hub model, which its rollout config records, from
    another path and with its own chat template: none of that is a difference in sampling or in the server. Each run's
    replies are its own, past the prompt the runs share."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT, meta=_served_meta(CHECKPOINT_MODEL), record=CHECKPOINT_RECORD)
    output = tmp_path / "comparison.json"
    assert compare_runs.main([f"base={base}", f"sft={sft}", "--output_path", str(output)]) == 0
    comparison = json.loads(output.read_text(encoding="utf-8"))
    printed = capsys.readouterr().out
    assert printed == f"{format_comparison(comparison)}\n"
    assert OTHER_COMMITS_LINE not in printed
    assert comparison["reference"] == "base"
    assert comparison["environment"] == {
        "env_type": "sparkpilot",
        "max_turns": 10,
        "num_samples": 1,
        "env_kwargs": {"backend": "replay"},
    }
    assert comparison["rows"] == {"ids": 3, "episodes_per_run": 3}
    assert list(comparison["runs"]) == ["base", "sft"]
    base_report = json.loads((base / "report.json").read_text(encoding="utf-8"))
    assert comparison["runs"]["base"] == {
        "directory": str(base),
        "commit": COMMIT,
        "model_volume": None,
        "chat_template": TEMPLATE,
        "dataset": None,
        "policy": "served",
        "model": "org/base",
        "sampling": {"backend": "vllm", "temperature": 0.7, "top_p": 0.95, "max_tokens": 4096},
        "totals": base_report["totals"],
        "by_group": base_report["by_group"],
        "versus_reference": None,
        "versus_reference_by_start_cell": None,
    }
    checkpoint = comparison["runs"]["sft"]
    assert (checkpoint["model"], checkpoint["model_volume"], checkpoint["chat_template"]) == (
        CHECKPOINT_MODEL,
        "sparkpilot-sft",
        None,
    )
    assert checkpoint["sampling"] == comparison["runs"]["base"]["sampling"]
    assert checkpoint["by_group"] == json.loads((sft / "report.json").read_text(encoding="utf-8"))["by_group"]
    assert checkpoint["versus_reference"] == _versus(better=["b"], same=2)
    assert checkpoint["versus_reference_by_start_cell"] == _by_start_cell(better=["agg_skew|b"], same=2)


DATASET = {"path": "/splits/holdout/sparkpilot_train.eval.jsonl", "rows": 626, "sha256": "ab" * 32}


def test_runs_on_a_rows_file_carry_it_and_the_text_names_it_with_its_hash_beside_the_commit(tmp_path, capsys):
    base = _write_run(tmp_path / "base", BASE, record=_served_record(dataset=DATASET))
    sft = _write_run(
        tmp_path / "sft", SFT, meta=_served_meta(CHECKPOINT_MODEL), record={**CHECKPOINT_RECORD, "dataset": DATASET}
    )
    output = tmp_path / "comparison.json"
    assert compare_runs.main([f"base={base}", f"sft={sft}", "--output_path", str(output)]) == 0
    comparison = json.loads(output.read_text(encoding="utf-8"))
    assert [run["dataset"] for run in comparison["runs"].values()] == [DATASET, DATASET]
    printed = capsys.readouterr().out
    named = re.findall(rf"^\s*rows\s+{re.escape(DATASET['path'])} \({DATASET['sha256'][:12]}\)$", printed, re.M)
    assert len(named) == 2


def test_a_row_is_better_or_worse_by_how_many_of_its_samples_a_run_fixed(tmp_path):
    """With two samples a row: a fixed in 2 of them beats 1, whichever sample the reference fixed."""
    base = [
        _episode("a", False),
        _episode("a", True, sample=1),
        _episode("b", True),
        _episode("b", True, sample=1),
        _episode("c", True),
        _episode("c", False, sample=1),
    ]
    sft = [
        _episode("a", True),
        _episode("a", True, sample=1),
        _episode("b", True),
        _episode("b", False, sample=1),
        _episode("c", False),
        _episode("c", True, sample=1),
    ]
    meta = _served_meta(num_samples=2)
    runs = [
        read_run("base", _write_run(tmp_path / "base", base, meta=meta)),
        read_run("sft", _write_run(tmp_path / "sft", sft, meta=meta)),
    ]
    reject_incomparable_runs(runs)
    comparison = build_comparison(runs)
    assert comparison["rows"] == {"ids": 3, "episodes_per_run": 6}
    assert comparison["runs"]["sft"]["versus_reference"] == _versus(better=["a"], same=1, worse=["b"])


def test_a_row_either_run_left_unscored_is_counted_apart_and_weighs_neither_way(tmp_path):
    """A generation error leaves an episode unjudged and the environment may mark one invalid: neither is scored,
    in the reference or in the run, so a row holding one is no verdict, though counting it would make a, b worse and
    f better."""
    base = [
        _episode("a", True),
        _episode("b", True),
        _episode("c", False),
        _episode("d", True),
        _episode("e", False),
        _episode("f", False, outcome="unjudged"),
    ]
    sft = [
        _episode("a", False, outcome="unjudged"),
        _episode("b", False, outcome="invalid"),
        _episode("c", True),
        _episode("d", False),
        _episode("e", False),
        _episode("f", True),
    ]
    runs = [read_run("base", _write_run(tmp_path / "base", base)), read_run("sft", _write_run(tmp_path / "sft", sft))]
    comparison = build_comparison(runs)
    assert comparison["runs"]["sft"]["versus_reference"] == _versus(
        better=["c"], same=1, worse=["d"], unscored=["a", "b", "f"]
    )
    table = _table(format_comparison(comparison))
    assert table["versus base"] == ["n/a", "better 1, same 1, worse 1, unscored 3"]
    assert (table["judged"], table["invalid"], table["agg_skew scored"]) == (["5", "5"], ["0", "1"], ["5/6", "4/6"])


def test_one_unscored_sample_leaves_its_row_unscored_whichever_sample_it_is(tmp_path):
    base = [
        _episode("a", False),
        _episode("a", False, sample=1),
        _episode("b", True),
        _episode("b", True, sample=1),
        _episode("c", False),
        _episode("c", False, sample=1),
    ]
    sft = [
        _episode("a", True),
        _episode("a", False, sample=1, outcome="invalid"),
        _episode("b", False, outcome="unjudged"),
        _episode("b", True, sample=1),
        _episode("c", True),
        _episode("c", False, sample=1),
    ]
    meta = _served_meta(num_samples=2)
    runs = [
        read_run("base", _write_run(tmp_path / "base", base, meta=meta)),
        read_run("sft", _write_run(tmp_path / "sft", sft, meta=meta)),
    ]
    assert build_comparison(runs)["runs"]["sft"]["versus_reference"] == _versus(better=["c"], unscored=["a", "b"])


def test_rows_and_start_cells_are_listed_in_the_order_of_their_text_not_the_order_played(tmp_path, capsys):
    base = [_episode("d", False), _episode("c", True), _episode("e", False), _episode("b", False), _episode("a", True)]
    sft = [
        _episode("d", True),
        _episode("c", False),
        _episode("e", False, outcome="unjudged"),
        _episode("b", True),
        _episode("a", False),
    ]
    runs = [read_run("base", _write_run(tmp_path / "base", base)), read_run("sft", _write_run(tmp_path / "sft", sft))]
    compared = build_comparison(runs)["runs"]["sft"]
    assert compared["versus_reference"] == _versus(better=["b", "d"], worse=["a", "c"], unscored=["e"])
    assert compared["versus_reference_by_start_cell"] == _by_start_cell(
        better=["agg_skew|b", "agg_skew|d"], same=1, worse=["agg_skew|a", "agg_skew|c"], unscored=["agg_skew|e"]
    )
    other = _write_run(tmp_path / "other", [*sft[:3], _episode("g", False), _episode("f", False)])
    error = _refusal(capsys, f"base={tmp_path / 'base'}", f"other={other}")
    assert (
        "base alone plays 2 episodes, such as agg_skew|a|r0, agg_skew|b|r0; other alone 2, such as agg_skew|f|r0, "
        "agg_skew|g|r0"
    ) in error


def test_a_start_cell_is_weighed_by_the_fixed_samples_of_all_its_rows_and_each_job_has_cells_of_its_own(tmp_path):
    """agg_skew's cell c1 holds three rows, started from other runs, one with an injected fault, under other budgets:
    the run fixes one more of them than the reference and the other two alike. Its cell c2 trades a fixed row for
    another. collect_big's cell c1 is a start cell of its own, which the run fixes less. By row, the runs differ in four
    rows."""
    base = [
        _episode("c1", True, run="r0|budget:1g"),
        _episode("c1", False, run="r1|budget:2g"),
        _episode("c1", False, run="fault:kill_executors|r0|budget:2g"),
        _episode("c2", True, run="r0"),
        _episode("c2", True, run="r1"),
        _episode("c2", False, run="r2"),
        _episode("c1", True, group="collect_big"),
    ]
    sft = [
        _episode("c1", True, run="r0|budget:1g"),
        _episode("c1", True, run="r1|budget:2g"),
        _episode("c1", False, run="fault:kill_executors|r0|budget:2g"),
        _episode("c2", False, run="r0"),
        _episode("c2", True, run="r1"),
        _episode("c2", True, run="r2"),
        _episode("c1", False, group="collect_big"),
    ]
    runs = [read_run("base", _write_run(tmp_path / "base", base)), read_run("sft", _write_run(tmp_path / "sft", sft))]
    reject_incomparable_runs(runs)
    compared = build_comparison(runs)["runs"]["sft"]
    assert compared["versus_reference_by_start_cell"] == _by_start_cell(
        better=["agg_skew|c1"], same=1, worse=["collect_big|c1"]
    )
    by_row = compared["versus_reference"]
    assert (by_row["better"], by_row["same"], by_row["worse"]) == (2, 3, 2)


def test_a_sample_left_unscored_counts_as_not_fixed_for_the_run_that_left_it_and_its_cell_is_named(tmp_path):
    """The run leaves invalid one of cell a's two rows, which the reference fixed both of, and the reference loses cell
    b's row, which the run fixes, to a generation error: a is worse and b better, where the comparison by row leaves
    both rows out. The run's invalid sample of cell c counts as not fixed though its report marks it fixed. Both runs
    fix cell d and score it in full."""
    base = [
        _episode("a", True),
        _episode("a", True, run="r1"),
        _episode("b", False, outcome="unjudged"),
        _episode("c", True),
        _episode("d", True),
    ]
    sft = [
        _episode("a", True),
        _episode("a", False, run="r1", outcome="invalid"),
        _episode("b", True),
        {**_episode("c", False, outcome="invalid"), "fixed": True},
        _episode("d", True),
    ]
    runs = [read_run("base", _write_run(tmp_path / "base", base)), read_run("sft", _write_run(tmp_path / "sft", sft))]
    compared = build_comparison(runs)["runs"]["sft"]
    assert compared["versus_reference_by_start_cell"] == _by_start_cell(
        better=["agg_skew|b"],
        same=1,
        worse=["agg_skew|a", "agg_skew|c"],
        unscored=["agg_skew|a", "agg_skew|b", "agg_skew|c"],
    )
    by_row = compared["versus_reference"]
    assert (by_row["better"], by_row["same"], by_row["worse"], by_row["unscored"]) == (0, 2, 0, 3)


@pytest.mark.parametrize(
    ("better", "worse", "p", "shown"),
    [
        (6, 0, 0.03125, "0.0312"),
        (5, 0, 0.0625, "0.0625"),
        (0, 0, 1.0, "1"),
        (8, 2, 0.109375, "0.109"),
        (2, 8, 0.109375, "0.109"),
        (3, 3, 1.0, "1"),
        (20, 0, 2**-19, "1.91e-06"),
        # Below 0.05, which two significant digits would show as 0.05.
        (42, 25, 0.049800114294728665, "0.0498"),
    ],
)
def test_the_start_cells_sign_test_gives_the_exact_two_sided_p_and_the_table_three_significant_digits_of_it(
    tmp_path, better, worse, p, shown
):
    """Each start cell holds one row: the run alone fixes the first ``better`` cells, the reference alone the next
    ``worse``, and both the last."""
    cells = [f"c{index:02}" for index in range(better + worse + 1)]
    base = [_episode(cell, index >= better) for index, cell in enumerate(cells)]
    sft = [_episode(cell, index < better or index == len(cells) - 1) for index, cell in enumerate(cells)]
    runs = [read_run("base", _write_run(tmp_path / "base", base)), read_run("sft", _write_run(tmp_path / "sft", sft))]
    comparison = build_comparison(runs)
    assert comparison["runs"]["sft"]["versus_reference_by_start_cell"] == _by_start_cell(
        better=[f"agg_skew|{cell}" for cell in cells[:better]],
        same=1,
        worse=[f"agg_skew|{cell}" for cell in cells[better:-1]],
        p=p,
    )
    assert _table(format_comparison(comparison))["versus base by start cell"] == [
        "n/a",
        f"better {better}, same 1, worse {worse}, unscored in 0, p {shown}",
    ]


@pytest.mark.parametrize("scripted_policy", ["rules", "rerun"])
def test_a_scripted_run_beside_served_ones_names_its_policy_and_no_model_and_no_sampling(tmp_path, scripted_policy):
    """A scripted run's meta line may hold a rollout config, which none of its turns reads and the comparison leaves
    aside, and its record holds no server command."""
    rules = _write_run(
        tmp_path / "rules",
        BASE,
        meta=_scripted_meta(
            scripted_policy=scripted_policy, rollout={**SAMPLING, "temperature": 1.0, "model_name": None}
        ),
        record=_scripted_record(),
    )
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT, meta=_served_meta(CHECKPOINT_MODEL), record=CHECKPOINT_RECORD)
    runs = [read_run("rules", rules), read_run("base", base), read_run("sft", sft)]
    reject_incomparable_runs(runs)
    compared = build_comparison(runs)["runs"]
    assert (compared["rules"]["policy"], compared["rules"]["model"], compared["rules"]["sampling"]) == (
        f"scripted:{scripted_policy}",
        None,
        None,
    )
    assert [compared[label]["policy"] for label in ("base", "sft")] == ["served", "served"]
    assert compared["base"]["versus_reference"] == _versus(same=3)


def test_served_runs_beside_a_scripted_reference_are_held_to_the_first_served_runs_sampling(tmp_path, capsys):
    rules = _write_run(tmp_path / "rules", BASE, meta=_scripted_meta(), record=_scripted_record())
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT, meta=_served_meta(CHECKPOINT_MODEL, rollout={**SAMPLING, "top_p": 1.0}))
    error = _refusal(capsys, f"rules={rules}", f"base={base}", f"sft={sft}")
    assert "  base and sft differ in the sampling setting top_p: base 0.95, sft 1.0\n" in error
    assert "rules and" not in error


@pytest.mark.parametrize(
    ("field", "value", "shown"),
    [
        ("env_type", "swe", ': base "sparkpilot", sft "swe"'),
        ("max_turns", 8, ": base 10, sft 8"),
        ("num_samples", 2, ": base 1, sft 2"),
        ("system_prompt", "You fix Spark jobs.", ""),
        ("tools", TOOLS[:0], ""),
        ("env_kwargs", {"backend": "live"}, ': base {"backend": "replay"}, sft {"backend": "live"}'),
        (
            "env_kwargs",
            {"backend": "replay", "replay_seed": 0},
            ': base {"backend": "replay"}, sft {"backend": "replay", "replay_seed": 0}',
        ),
    ],
)
def test_runs_of_another_environment_are_refused_naming_both_runs_and_the_field(tmp_path, capsys, field, value, shown):
    """The system prompt and the tools are named, not shown. Every run is held to the first, the third as the
    second."""
    base = _write_run(tmp_path / "base", BASE)
    mid = _write_run(tmp_path / "mid", BASE)
    sft = _write_run(tmp_path / "sft", SFT, meta=_served_meta(**{field: value}))
    output = tmp_path / "comparison.json"
    error = _refusal(capsys, f"base={base}", f"mid={mid}", f"sft={sft}", "--output_path", str(output))
    assert f"error: the runs are not comparable:\n  base and sft differ in {field}{shown}\n{REMEDY}\n" in error
    assert not output.exists()


def test_served_runs_sampled_with_other_settings_are_refused_naming_each_setting_and_both_values(tmp_path, capsys):
    base = _write_run(tmp_path / "base", BASE)
    mid = _write_run(tmp_path / "mid", BASE, meta=_served_meta(CHECKPOINT_MODEL), record=CHECKPOINT_RECORD)
    rollout = {**SAMPLING, "temperature": 0.2, "min_p": 0.1, "model_name": CHECKPOINT_MODEL}
    sft = _write_run(tmp_path / "sft", SFT, meta=_served_meta(CHECKPOINT_MODEL, rollout=rollout))
    error = _refusal(capsys, f"base={base}", f"mid={mid}", f"sft={sft}")
    assert "  base and sft differ in the sampling setting temperature: base 0.7, sft 0.2\n" in error
    assert "  base and sft differ in the sampling setting min_p: base null, sft 0.1\n" in error
    assert "model_name" not in error
    assert "mid and" not in error and "and mid" not in error


@pytest.mark.parametrize(
    "extra_args",
    [("--gpu-memory-utilization", "0.85"), ("--max-num-seqs", "2")],
    ids=["serve_args", "tuned flag"],
)
def test_served_runs_whose_server_commands_differ_past_the_model_are_refused_showing_both(
    tmp_path, capsys, extra_args
):
    """The second run serves a checkpoint with its own template, which differs only in what names the model."""
    base = _write_run(tmp_path / "base", BASE)
    mid = _write_run(tmp_path / "mid", BASE, meta=_served_meta(CHECKPOINT_MODEL), record=CHECKPOINT_RECORD)
    command = _serve_command("org/base", "org/base", chat_template="/sparkpilot/chat_template.jinja")
    sft = _write_run(tmp_path / "sft", SFT, record=_served_record(serve_command=[*command, *extra_args]))
    error = _refusal(capsys, f"base={base}", f"mid={mid}", f"sft={sft}")
    ours = shlex.join(resolve_serve_settings(command))
    theirs = shlex.join(resolve_serve_settings([*command, *extra_args]))
    shown = "the model's path, served name and chat template aside"
    assert (
        f"  base and sft ran other server commands, {shown}:\n    base {ours}\n    sft {theirs}\n{REMEDY}\n" in error
    )
    assert theirs == f"{ours} {shlex.join(extra_args)}"
    assert "org/base" not in ours and "chat_template.jinja" not in ours


def test_runs_from_other_commits_are_refused_naming_both_unless_allowed_and_then_the_text_says_so(tmp_path, capsys):
    base = _write_run(tmp_path / "base", BASE)
    mid = _write_run(tmp_path / "mid", BASE)
    sft = _write_run(tmp_path / "sft", SFT, record=_served_record(commit=OTHER_COMMIT))
    runs = [f"base={base}", f"mid={mid}", f"sft={sft}"]
    error = _refusal(capsys, *runs)
    differences = "  base and sft ran from other commits: base 0123456789ab, sft fedcba987654\n"
    assert f"error: the runs are not comparable:\n{differences}{REMEDY}{COMMITS_REMEDY}\n" in error

    assert compare_runs.main([*runs, "--allow_different_commits"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == [
        '3 rows, 3 episodes per run: env_type "sparkpilot", max_turns 10, num_samples 1, env_kwargs {"backend": '
        '"replay"}',
        "reference: base",
        OTHER_COMMITS_LINE,
    ]
    assert lines.count(OTHER_COMMITS_LINE) == 1


def test_runs_from_other_commits_that_differ_in_more_are_refused_for_that_as_well_when_allowed(tmp_path, capsys):
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT, meta=_served_meta(max_turns=8), record=_served_record(commit=OTHER_COMMIT))
    error = _refusal(capsys, f"base={base}", f"sft={sft}", "--allow_different_commits")
    assert (
        f"error: the runs are not comparable:\n  base and sft differ in max_turns: base 10, sft 8\n{REMEDY}\n" in error
    )


def test_runs_that_played_other_rows_are_refused_with_the_count_only_each_played_and_example_ids(tmp_path, capsys):
    base = _write_run(tmp_path / "base", BASE)
    others = [*SFT[:2], _episode("e", False), _episode("d", False), _episode("f", True), _episode("g", False)]
    sft = _write_run(tmp_path / "sft", others)
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    rows = (
        "base and sft play other rows: base alone plays 1 episodes, such as collect_big|c|r0; sft alone 4, such as "
        "agg_skew|d|r0, agg_skew|e|r0, agg_skew|f|r0"
    )
    assert f"  {rows}\n" in error


@pytest.mark.parametrize(
    ("episodes", "rows"),
    [
        ([*SFT, _episode("d", False)], "base alone plays 0 episodes; sft alone 1, such as agg_skew|d|r0"),
        (SFT[:2], "base alone plays 1 episodes, such as collect_big|c|r0; sft alone 0"),
        (
            [*SFT[:2], _episode("c", False, sample=1, group="collect_big")],
            "base alone plays 1 episodes, such as collect_big|c|r0; sft alone 1, such as collect_big|c|r0",
        ),
    ],
    ids=["more", "fewer", "another sample"],
)
def test_a_run_that_played_more_fewer_or_other_samples_than_the_first_is_refused(tmp_path, capsys, episodes, rows):
    """Held to the first as the second run is, the third alone differs."""
    base = _write_run(tmp_path / "base", BASE)
    mid = _write_run(tmp_path / "mid", BASE)
    sft = _write_run(tmp_path / "sft", episodes)
    error = _refusal(capsys, f"base={base}", f"mid={mid}", f"sft={sft}")
    assert f"error: the runs are not comparable:\n  base and sft play other rows: {rows}\n{REMEDY}\n" in error


def test_runs_whose_tasks_differ_on_a_row_both_recorded_are_refused(tmp_path, capsys):
    """Row c is not recorded in the second run, so its prompt goes unread there."""
    base = _write_run(tmp_path / "base", BASE)
    unrecorded = [*SFT[:2], _episode("c", False, group="collect_big", recorded=False)]
    prompts = {_row("b"): "Fix another job.", _row("c", job="collect_big"): "Fix a third."}
    sft = _write_run(tmp_path / "sft", unrecorded, prompts=prompts)
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert (
        "error: the runs are not comparable:\n  the prompts of base and sft differ in 1 episodes, such as "
        "agg_skew|b|r0\n" in error
    )


@pytest.mark.parametrize(
    ("system", "task"),
    [("You tune Spark jobs.", None), (SYSTEM, "Fix another job.")],
    ids=["system prompt", "task"],
)
def test_runs_whose_prompts_differ_in_or_past_a_system_prompt_ahead_of_the_task_are_refused(
    tmp_path, capsys, system, task
):
    """Each episode opens with a system prompt, then the task; the second run's row b differs in one of them."""
    systems = dict.fromkeys((episode["id"] for episode in BASE), SYSTEM)
    base = _write_run(tmp_path / "base", BASE, systems=systems)
    prompts = None if task is None else {_row("b"): task}
    sft = _write_run(tmp_path / "sft", SFT, systems=systems | {_row("b"): system}, prompts=prompts)
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert (
        "error: the runs are not comparable:\n  the prompts of base and sft differ in 1 episodes, such as "
        "agg_skew|b|r0\n" in error
    )


def test_runs_that_share_each_episodes_system_prompt_and_task_are_comparable_whatever_follows(tmp_path):
    """From the first assistant turn on, each run's messages are its own."""
    systems = dict.fromkeys((episode["id"] for episode in BASE), SYSTEM)
    runs = [
        read_run("base", _write_run(tmp_path / "base", BASE, systems=systems)),
        read_run("sft", _write_run(tmp_path / "sft", SFT, systems=systems)),
    ]
    ours, theirs = (run.episodes[1]["messages"] for run in runs)
    assert ours[:2] == theirs[:2] and ours[0]["role"] == "system" and ours[2:] != theirs[2:]
    reject_incomparable_runs(runs)


def test_the_table_has_a_column_per_run_and_fits_120_columns_with_a_long_model_name(tmp_path):
    """The reference serves a Hub model with the template it ships, the other run a checkpoint with its own; the
    other run's episode c was marked invalid, and its b carries no objective."""
    long_name = "sparkpilot-sft/checkpoints/nemotron-3.5-lightning-base-sparkpilot-sft-full/checkpoint-12000"
    other = [
        SFT[0],
        _episode("b", True, objective=None),
        _episode("c", False, group="collect_big", outcome="invalid"),
    ]
    runs = [
        read_run("base", _write_run(tmp_path / "base", BASE)),
        read_run("sft", _write_run(tmp_path / "sft", other, meta=_served_meta(long_name), record=CHECKPOINT_RECORD)),
    ]
    text = format_comparison(build_comparison(runs))
    lines = text.splitlines()
    assert max(len(line) for line in lines) <= 120, text
    assert lines[:11] == [
        '3 rows, 3 episodes per run: env_type "sparkpilot", max_turns 10, num_samples 1, env_kwargs {"backend": '
        '"replay"}',
        "reference: base",
        "",
        "base  policy   served",
        "      model    org/base",
        f"      template {TEMPLATE}",
        "      commit   0123456789ab",
        "sft   policy   served",
        f"      model    {long_name}",
        "      template the model's own",
        "      commit   0123456789ab",
    ]
    table = _table(text)
    assert list(table) == [
        "base",
        "episodes",
        "judged",
        "invalid",
        "closed_loop",
        "fixed",
        "mean_objective",
        "agg_skew fixed",
        "agg_skew scored",
        "agg_skew mean_objective",
        "collect_big fixed",
        "collect_big scored",
        "collect_big mean_objective",
        "versus base",
        "versus base by start cell",
    ]
    assert table["base"] == ["sft"]
    assert table["fixed"] == ["1", "2"]
    assert table["invalid"] == ["0", "1"]
    assert table["mean_objective"] == ["0.3000", "n/a"]
    assert table["agg_skew fixed"] == ["1/2", "2/2"]
    assert table["agg_skew scored"] == ["2/2", "2/2"]
    assert table["agg_skew mean_objective"] == ["0.4500", "n/a"]
    assert table["collect_big scored"] == ["1/1", "0/1"]
    assert table["collect_big mean_objective"] == ["0.0000", "n/a"]
    assert table["versus base"] == ["n/a", "better 1, same 1, worse 0, unscored 1"]
    assert table["versus base by start cell"] == ["n/a", "better 1, same 2, worse 0, unscored in 1, p 1"]


def test_a_scripted_runs_header_names_no_template_and_a_template_only_a_served_run_has(tmp_path):
    runs = [
        read_run("rules", _write_run(tmp_path / "rules", BASE, meta=_scripted_meta(), record=_scripted_record())),
        read_run("base", _write_run(tmp_path / "base", BASE)),
    ]
    header = format_comparison(build_comparison(runs)).split("\n\n")[1].splitlines()
    assert header == [
        "rules  policy   scripted:rules",
        "       model    n/a",
        "       commit   0123456789ab",
        "base   policy   served",
        "       model    org/base",
        f"       template {TEMPLATE}",
        "       commit   0123456789ab",
    ]


def test_the_table_holds_every_total_and_group_any_run_reports_in_sorted_order(tmp_path):
    """A total or a group only a later run reports still gets its row, the runs without it n/a; broadcast_join, which
    the later run reports last, sorts between the reference's two."""
    runs = [read_run("base", _write_run(tmp_path / "base", BASE)), read_run("sft", _write_run(tmp_path / "sft", SFT))]
    comparison = build_comparison(runs)
    later = comparison["runs"]["sft"]
    later["totals"]["unrecorded"] = 2
    later["by_group"]["shuffle_spill"] = _totals([_episode("d", True, group="shuffle_spill", objective=0.5)])
    later["by_group"]["broadcast_join"] = _totals([_episode("e", False, group="broadcast_join")])
    table = _table(format_comparison(comparison))
    assert table["unrecorded"] == ["n/a", "2"]
    assert table["shuffle_spill fixed"] == ["n/a", "1/1"]
    assert table["shuffle_spill scored"] == ["n/a", "1/1"]
    assert table["shuffle_spill mean_objective"] == ["n/a", "0.5000"]
    assert [name.removesuffix(" fixed") for name in table if name.endswith(" fixed")] == [
        "agg_skew",
        "broadcast_join",
        "collect_big",
        "shuffle_spill",
    ]


def test_the_text_and_the_page_read_alike_which_episodes_were_scored_the_groups_and_whether_the_commits_differ(
    tmp_path,
):
    """The second run's episode c was marked invalid, it alone reports broadcast_join, which sorts between the
    reference's groups, and it ran from another commit."""
    other = [*SFT[:2], _episode("c", False, group="collect_big", outcome="invalid")]
    runs = [
        read_run("base", _write_run(tmp_path / "base", BASE)),
        read_run("sft", _write_run(tmp_path / "sft", other, record=_served_record(commit=OTHER_COMMIT))),
    ]
    comparison = build_comparison(runs)
    comparison["runs"]["sft"]["by_group"]["broadcast_join"] = _totals([_episode("e", False, group="broadcast_join")])
    text = format_comparison(comparison)
    table = _table(text)
    episodes = {run.label: list(zip(run.report["episodes"], run.episodes, strict=True)) for run in runs}
    data = build_dashboard_data(comparison, episodes)
    groups = [job["group"] for job in data["jobs"]]
    assert groups == ["agg_skew", "broadcast_join", "collect_big"]
    assert [table[f"{group} scored"] for group in groups] == [
        [cell and f"{cell['scored']}/{cell['episodes']}" or "n/a" for cell in job["cells"]] for job in data["jobs"]
    ]
    assert table["collect_big scored"] == ["1/1", "0/1"]
    assert [row["cells"][1]["scored"] for row in data["rows"]] == [1, 1, 0]
    assert OTHER_COMMITS_LINE in text.splitlines()
    assert data["commits_differ"] is True


@pytest.mark.parametrize("option", FILE_OPTIONS)
def test_the_comparison_is_written_only_to_a_new_file(tmp_path, capsys, option):
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    output = tmp_path / "comparison.out"
    output.write_text("another comparison\n", encoding="utf-8")
    error = _refusal(capsys, f"base={base}", f"sft={sft}", option, str(output))
    assert f"{option} {output} already exists: name a new file" in error
    assert output.read_text(encoding="utf-8") == "another comparison\n"


@pytest.mark.parametrize("raced", FILE_OPTIONS)
def test_a_file_another_command_wrote_there_after_the_check_is_kept_and_none_of_this_runs_is_left(
    tmp_path, monkeypatch, raced
):
    """Another command writes the JSON's or the page's file between the check and the write: this one fails rather
    than overwrite it, and removes the JSON it wrote before the page's turn came."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    paths = {"--output_path": tmp_path / "comparison.json", "--dashboard_path": tmp_path / "comparison.html"}
    parse_args = compare_runs.parse_args

    def parse_and_race(argv):
        args = parse_args(argv)
        paths[raced].write_text("another command's file\n", encoding="utf-8")
        return args

    monkeypatch.setattr(compare_runs, "parse_args", parse_and_race)
    with pytest.raises(FileExistsError):
        compare_runs.main([f"base={base}", f"sft={sft}", *(part for item in paths.items() for part in map(str, item))])
    assert paths[raced].read_text(encoding="utf-8") == "another command's file\n"
    assert [path.name for path in tmp_path.iterdir() if path.is_file()] == [paths[raced].name]


class _FailingFile:
    """A file each write to which raises ``error``."""

    def __init__(self, file, error):
        self.file = file
        self.error = error

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.file.close()

    def write(self, text):
        raise self.error


@pytest.mark.parametrize(
    ("failing", "when", "error"),
    [
        ("comparison.html", "open", OSError(22, "Invalid argument")),
        ("comparison.json", "write", OSError(28, "No space left on device")),
        ("comparison.html", "write", KeyboardInterrupt()),
    ],
    ids=["the page's file cannot be created", "the JSON cannot be written", "the page's write is interrupted"],
)
def test_a_file_that_cannot_be_created_or_written_leaves_none_of_this_runs_files_and_raises(
    tmp_path, monkeypatch, failing, when, error
):
    """Each failure comes once the JSON's file is created: the page's file cannot be created, as Windows refuses a name
    such as page<.html; the disk fills while the JSON is written; or the keyboard interrupts the page's write."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    output = tmp_path / "comparison.json"
    page = tmp_path / "comparison.html"
    open_file = Path.open

    def open_or_fail(path, *arguments, **options):
        if path.name != failing:
            return open_file(path, *arguments, **options)
        if when == "open":
            raise error
        return _FailingFile(open_file(path, *arguments, **options), error)

    monkeypatch.setattr(Path, "open", open_or_fail)
    with pytest.raises(type(error)) as raised:
        compare_runs.main([f"base={base}", f"sft={sft}", "--output_path", str(output), "--dashboard_path", str(page)])
    assert raised.value is error
    assert not output.exists()
    assert not page.exists()


@pytest.mark.parametrize("option", FILE_OPTIONS)
def test_a_comparison_file_in_a_directory_that_does_not_exist_is_refused_before_anything_is_printed(
    tmp_path, capsys, option
):
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    output = tmp_path / "missing" / "comparison.out"
    error = _refusal(capsys, f"base={base}", f"sft={sft}", option, str(output))
    assert f"{option} {output}: its directory {output.parent} does not exist: name a file in a directory" in error
    assert not output.parent.exists()


@pytest.mark.parametrize("spelling", ["the same", "relative"])
def test_one_file_named_for_both_the_json_and_the_page_is_refused(tmp_path, capsys, monkeypatch, spelling):
    """However the two options spell it: by the same path, or one by a path relative to the working directory."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "comparison.out"
    page = output if spelling == "the same" else Path(output.name)
    error = _refusal(capsys, f"base={base}", f"sft={sft}", "--output_path", str(output), "--dashboard_path", str(page))
    assert f"--output_path {output} and --dashboard_path {page} name the same file: give each a file of" in error
    assert not output.exists()


def test_the_page_holds_the_comparison_and_each_runs_episodes_and_names_no_run_directory(tmp_path, capsys):
    """The page is built from the comparison the JSON holds and each run's episodes as its report and its trajectories
    give them, in their files' order."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    output = tmp_path / "comparison.json"
    page = tmp_path / "comparison.html"
    arguments = [f"base={base}", f"sft={sft}", "--output_path", str(output), "--dashboard_path", str(page)]
    assert compare_runs.main(arguments) == 0
    comparison = json.loads(output.read_text(encoding="utf-8"))
    assert capsys.readouterr().out == f"{format_comparison(comparison)}\n"
    episodes = {}
    for run in (base, sft):
        reported = json.loads((run / "report.json").read_text(encoding="utf-8"))["episodes"]
        trajectories = (run / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()
        _, *lines = (json.loads(line) for line in trajectories)
        episodes[run.name] = list(zip(reported, lines, strict=True))
    text = page.read_text(encoding="utf-8")
    assert text == build_dashboard(comparison, episodes)
    assert f"sft reran row {_row('b')}." in text
    assert tmp_path.name not in text


@pytest.mark.parametrize(("option", "written"), [("--output_path", "comparison.json"), ("--dashboard_path", "page")])
def test_each_file_is_written_under_its_own_option_alone(tmp_path, monkeypatch, option, written):
    """The JSON alone, or the page alone, is all the command writes."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    monkeypatch.chdir(tmp_path)
    assert compare_runs.main([f"base={base}", f"sft={sft}", option, written]) == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == ["base", written, "sft"]
    for run in (base, sft):
        assert sorted(path.name for path in run.iterdir()) == ["report.json", "run.json", "trajectories.jsonl"]
    text = (tmp_path / written).read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>") is (option == "--dashboard_path")


def test_a_page_that_cannot_be_built_leaves_neither_file(tmp_path, monkeypatch):
    """The page is built before either file is created, so a template it cannot be built from creates neither."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    template = tmp_path / "dashboard.html"
    template.write_text("<!DOCTYPE html>\n", encoding="utf-8")
    monkeypatch.setattr(dashboard, "_TEMPLATE", template)
    output = tmp_path / "comparison.json"
    page = tmp_path / "comparison.html"
    with pytest.raises(ValueError, match=f"holds {dashboard._DATA_PLACEHOLDER} 0 times"):
        compare_runs.main([f"base={base}", f"sft={sft}", "--output_path", str(output), "--dashboard_path", str(page)])
    assert not output.exists()
    assert not page.exists()


def _write_record(**fields):
    def prepare(directory):
        record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        (directory / "run.json").write_text(json.dumps(record | fields), encoding="utf-8")

    return prepare


def _drop_record_field(field):
    def prepare(directory):
        record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        del record[field]
        (directory / "run.json").write_text(json.dumps(record), encoding="utf-8")

    return prepare


def _edit_report(edit):
    def prepare(directory):
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        edit(report)
        (directory / "report.json").write_text(json.dumps(report), encoding="utf-8")

    return prepare


def _edit_lines(edit):
    """Edits the trajectories' lines, each read as JSON, and writes them back."""

    def prepare(directory):
        path = directory / "trajectories.jsonl"
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        edit(lines)
        path.write_text("".join(f"{json.dumps(line)}\n" for line in lines), encoding="utf-8")

    return prepare


def _write_text(name, text, encoding="utf-8"):
    def prepare(directory):
        (directory / name).write_text(text, encoding=encoding)

    return prepare


def _with_bom(name):
    def prepare(directory):
        (directory / name).write_bytes(b"\xef\xbb\xbf" + (directory / name).read_bytes())

    return prepare


def _in_utf16(name):
    def prepare(directory):
        (directory / name).write_text((directory / name).read_text(encoding="utf-8"), encoding="utf-16")

    return prepare


def _truncate(name):
    def prepare(directory):
        text = (directory / name).read_text(encoding="utf-8")
        (directory / name).write_text(text[: -len(text) // 4], encoding="utf-8")

    return prepare


def _drop(*names):
    def prepare(directory):
        for name in names:
            (directory / name).unlink()

    return prepare


def _set_line(number, value):
    return _edit_lines(lambda lines: lines.__setitem__(number, value))


def _set_in_line(number, **fields):
    return _edit_lines(lambda lines: lines[number].update(fields))


def _drop_from_line(number, field):
    return _edit_lines(lambda lines: lines[number].pop(field))


def _set_in_reported_episode(number, **fields):
    return _edit_report(lambda report: report["episodes"][number].update(fields))


def _swap_reported_samples(report):
    first, second = report["episodes"][0], report["episodes"][1]
    first["sample_index"], second["sample_index"] = second["sample_index"], first["sample_index"]


@pytest.mark.parametrize(
    ("prepare", "refusal"),
    [
        (_drop("run.json"), "holds no run.json: pass the --output_dir of a finished modal_episodes.py run"),
        (_with_bom("run.json"), "run.json is not valid JSON (Unexpected UTF-8 BOM"),
        (_write_text("run.json", "[]"), f"run.json holds no JSON object: {REPLAY}"),
        (_write_record(finished=False), f"run.json records a run that did not finish: {REPLAY}"),
        (
            _write_record(server_exit_code=137),
            "run.json records that the vLLM server exited with 137 before the episodes ended, so the requests after "
            f"that went unanswered: {REPLAY}",
        ),
        (_write_record(server_exit_code=0), "run.json records that the vLLM server exited with 0 before the episodes"),
        (
            _write_record(acceptance_error="exited with 1"),
            f"records that the acceptance check wrote no report: {REPLAY}",
        ),
        (_drop_record_field("commit"), f"run.json records no commit: {REPLAY}"),
        (_drop_record_field("serve_command"), "run.json records no serve_command, which a served run's record"),
        (_drop("report.json"), "holds no report.json: pass the --output_dir of a finished modal_episodes.py run"),
        (_drop("trajectories.jsonl"), "holds no trajectories.jsonl: pass the --output_dir of a finished"),
        (_in_utf16("report.json"), "report.json cannot be read as UTF-8 text ("),
        (_write_text("report.json", ""), "report.json is not valid JSON (Expecting value"),
        (_truncate("report.json"), "report.json is not valid JSON ("),
        (_write_text("report.json", "[]"), f"report.json holds no JSON object: {REWRITE}"),
        (_edit_report(lambda report: report.update(totals=None)), TOTALS),
        (_edit_report(lambda report: report["totals"].pop("mean_objective")), TOTALS),
        (_edit_report(lambda report: report.pop("by_group")), TOTALS),
        (_edit_report(lambda report: report["by_group"]["agg_skew"].pop("judged")), TOTALS),
        (_edit_report(lambda report: report["by_group"].update(agg_skew=None)), TOTALS),
        (_edit_report(lambda report: report["by_group"]["agg_skew"].update(judged=None)), TOTALS),
        (_edit_report(lambda report: report["totals"].update(episodes="3")), TOTALS),
        (_edit_report(lambda report: report["totals"].update(fixed=1.0)), TOTALS),
        (_edit_report(lambda report: report["by_group"]["agg_skew"].update(mean_objective="0.5")), TOTALS),
        (_edit_report(lambda report: report.update(episodes=None)), EPISODES),
        (_edit_report(lambda report: report["episodes"][1].pop("id")), EPISODES),
        (_edit_report(lambda report: report["episodes"][1].pop("group")), EPISODES),
        (_edit_report(lambda report: report["episodes"][1].pop("sample_index")), EPISODES),
        (_edit_report(lambda report: report["episodes"][1].pop("judged")), EPISODES),
        (_edit_report(lambda report: report["episodes"][1].pop("fixed")), EPISODES),
        (_set_in_reported_episode(1, fixed=None), EPISODES),
        (_set_in_reported_episode(1, recorded=None), EPISODES),
        (_set_in_reported_episode(1, judged={"objective": 0.0, "reward": 0.0}), EPISODES),
        (_set_in_reported_episode(1, judged={"invalid": None, "objective": 0.0}), EPISODES),
        (_set_in_reported_episode(1, judged={"invalid": None, "reward": 0.0}), EPISODES),
        (_set_in_reported_episode(1, judged="no"), EPISODES),
        (_edit_report(lambda report: report["episodes"].__setitem__(1, [])), EPISODES),
        (_truncate("trajectories.jsonl"), "trajectories.jsonl line 3 is not valid JSON ("),
        (_with_bom("trajectories.jsonl"), "trajectories.jsonl line 1 is not valid JSON (Unexpected UTF-8 BOM"),
        (_in_utf16("trajectories.jsonl"), "trajectories.jsonl cannot be read as UTF-8 text ("),
        (_set_line(2, ["episode"]), f"trajectories.jsonl line 3 holds no JSON object: {REPLAY}"),
        (_edit_lines(lambda lines: lines.pop(0)), "trajectories.jsonl does not open with a meta line"),
        (_write_text("trajectories.jsonl", ""), "trajectories.jsonl does not open with a meta line"),
        (
            _edit_lines(lambda lines: [lines[0].pop(field) for field in ("num_samples", "tools")]),
            "trajectories.jsonl opens with a meta line that records no num_samples, tools, which the runs compared must "
            f"share: {REPLAY}",
        ),
        (
            _drop_from_line(0, "rollout"),
            f"trajectories.jsonl opens with a served run's meta line holding no rollout config, which eval_env.py "
            f"records: {REPLAY}",
        ),
        (_set_in_line(0, rollout=None), "opens with a served run's meta line holding no rollout config"),
        (
            _set_in_line(2, id=None),
            "trajectories.jsonl holds 1 episodes with no row id or sample index to pair them with another run's by",
        ),
        (_drop_from_line(3, "sample_index"), "trajectories.jsonl holds 1 episodes with no row id or sample index"),
        (_set_in_line(1, messages=None), "trajectories.jsonl holds 1 episodes whose messages are no list of objects"),
        (_set_in_line(1, messages=["hello"]), "trajectories.jsonl holds 1 episodes whose messages are no list of"),
        (
            _set_in_line(2, id=_row("a")),
            f"trajectories.jsonl plays 1 samples of a row more than once, such as agg_skew|a|r0: {REPLAY}",
        ),
        (_edit_report(lambda report: report["episodes"].pop()), OTHER_EPISODES),
        (_set_in_reported_episode(1, recorded=False), OTHER_EPISODES),
        (_drop_from_line(2, "messages"), OTHER_EPISODES),
        (_set_in_line(2, reward=0.5), OTHER_EPISODES),
    ],
    ids=[
        "no run record",
        "run record with a BOM",
        "run record a list",
        "unfinished",
        "server exited",
        "server exited with 0",
        "check failed",
        "no commit",
        "served with no serve_command",
        "no report",
        "no trajectories",
        "report in UTF-16",
        "empty report",
        "truncated report",
        "report a list",
        "totals null",
        "no mean_objective",
        "no by_group",
        "group with no judged",
        "group totals null",
        "group judged null",
        "episodes a string",
        "fixed a float",
        "group mean_objective a string",
        "episodes null",
        "episode with no id",
        "episode with no group",
        "episode with no sample_index",
        "episode with no judged",
        "episode with no fixed",
        "fixed null",
        "recorded null",
        "judged with no invalid",
        "judged with no reward",
        "judged with no objective",
        "judged a string",
        "episode a list",
        "truncated trajectories",
        "trajectories with a BOM",
        "trajectories in UTF-16",
        "episode line a list",
        "no meta",
        "empty trajectories",
        "meta with no num_samples or tools",
        "served with no rollout",
        "served with a null rollout",
        "no row id",
        "no sample index",
        "messages null",
        "messages of text",
        "a sample played twice",
        "other episodes",
        "reported unrecorded",
        "recorded with no messages",
        "another reward",
    ],
)
def test_a_run_directory_the_comparison_cannot_read_is_refused_naming_it(tmp_path, capsys, prepare, refusal):
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    prepare(sft)
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert f"error: sft={sft}" in error
    assert refusal in error


def test_a_report_whose_samples_are_another_order_than_the_trajectories_is_refused(tmp_path, capsys):
    """Both hold the same row ids in the same order, so only the sample indexes tell them apart."""
    meta = _served_meta(num_samples=2)
    base = _write_run(tmp_path / "base", [_episode("a", True), _episode("a", False, sample=1)], meta=meta)
    sft = _write_run(tmp_path / "sft", [_episode("a", True), _episode("a", False, sample=1)], meta=meta)
    _edit_report(_swap_reported_samples)(sft)
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert f"sft={sft}: {OTHER_EPISODES}" in error


def test_another_runs_report_of_the_same_samples_is_refused_by_the_reward_it_gives(tmp_path, capsys):
    """The first run's report in the second run's directory, whose episodes differ only in row c's reward."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", [*BASE[:2], _episode("c", False, group="collect_big", reward=0.5)])
    (sft / "report.json").write_bytes((base / "report.json").read_bytes())
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert f"sft={sft}: {OTHER_EPISODES}" in error


@pytest.mark.parametrize(
    ("episode", "edit"),
    [
        (_episode("c", False, group="collect_big", reward=0.5, outcome="invalid"), _set_in_line(3, reward=0.0)),
        (_episode("c", False, group="collect_big", reward=0.5, recorded=False), _set_in_line(3, reward=0.0)),
        (_episode("c", False, group="collect_big", reward=0.5), _set_in_line(3, reward=None)),
        (_episode("c", False, group="collect_big", reward=0.5), _drop_from_line(3, "reward")),
    ],
    ids=["marked invalid", "no messages", "null reward", "no reward"],
)
def test_a_judged_episode_whose_reported_reward_is_not_its_lines_is_refused(tmp_path, capsys, episode, edit):
    """However the episode ended and whatever its line holds, the report gives row c the reward 0.5."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", [*SFT[:2], episode])
    edit(sft)
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert f"sft={sft}: {OTHER_EPISODES}" in error


@pytest.mark.parametrize("field", ["env_type", "max_turns", "num_samples", "system_prompt", "tools", "env_kwargs"])
def test_a_meta_line_missing_any_field_of_the_environment_is_refused_naming_it(tmp_path, capsys, field):
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    _drop_from_line(0, field)(sft)
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert f"sft={sft}: trajectories.jsonl opens with a meta line that records no {field}, which the runs" in error


@pytest.mark.parametrize(
    "row_id",
    ["b", "agg_skew|b", "|b|r0", "agg_skew||r0", 7],
    ids=["one field", "no starting run", "an empty job", "an empty cell", "a number"],
)
def test_a_row_id_that_opens_with_no_start_cell_is_refused_naming_the_run_and_the_id(tmp_path, capsys, row_id):
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    _set_in_line(2, id=row_id)(sft)
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert (
        f"error: sft={sft}: trajectories.jsonl holds 1 episodes whose row id opens with no start cell, "
        f"<job>|<cell_id>|, as a SparkPilot spark_job_id does, such as {row_id}: the comparison weighs runs by start "
        "cell, so pass a run of SparkPilot rows, whose ids are their spark_job_id\n"
    ) in error


@pytest.mark.parametrize(
    ("prepare", "refusal"),
    [
        (
            [_drop("report.json", "trajectories.jsonl"), _write_record(finished=False, server_exit_code=-9)],
            "run.json records a run that did not finish",
        ),
        (
            [_drop("report.json"), _write_record(server_exit_code=-9, acceptance_error="exited with 1")],
            "run.json records that the vLLM server exited with -9",
        ),
        (
            [_drop("report.json"), _write_record(acceptance_error="exited with 1")],
            "run.json records that the acceptance check wrote no report",
        ),
    ],
    ids=["unfinished before the server", "server before the check", "check before the missing report"],
)
def test_a_run_record_that_explains_a_missing_report_is_what_the_refusal_names(tmp_path, capsys, prepare, refusal):
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    for step in prepare:
        step(sft)
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert f"error: sft={sft}: {refusal}" in error
    assert "holds no report.json" not in error


def test_a_scripted_run_needs_no_rollout_config_or_server_command(tmp_path):
    rules = _write_run(tmp_path / "rules", BASE, meta=_scripted_meta(), record=_scripted_record())
    assert read_run("rules", rules).meta["policy"] == "scripted"


def test_a_reported_episode_of_no_group_is_read(tmp_path):
    """acceptance.py reports the group a row names, and None for a row that names none."""
    sft = _write_run(tmp_path / "sft", SFT)
    _set_in_reported_episode(1, group=None)(sft)
    assert read_run("sft", sft).report["episodes"][1]["group"] is None


def test_a_run_directory_the_host_cannot_open_is_refused_through_the_parser(tmp_path, capsys, monkeypatch):
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    is_file = Path.is_file

    def denied(path):
        if path == sft / "run.json":
            raise PermissionError(13, "Permission denied", str(path))
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", denied)
    assert "[Errno 13] Permission denied" in _refusal(capsys, f"base={base}", f"sft={sft}")


@pytest.mark.parametrize(
    ("arguments", "refusal"),
    [
        (["base=runs/base"], "one run named: name two or more, the first the reference"),
        (["base=runs/a", "sft=runs/b", "base=runs/c"], "label base names more than one run"),
        (["base=runs/base", "runs/sft"], "'runs/sft': name a run as <label>=<run dir>"),
        (["base=runs/base", "=runs/sft"], "'=runs/sft': name a run as <label>=<run dir>"),
        (["base=runs/base", "sft="], "'sft=': name a run as <label>=<run dir>"),
        (
            ["base=runs/a", "mid=runs/b", "sft=runs/./a/"],
            "base, sft name the same run directory: give each label a run of its own",
        ),
    ],
)
def test_runs_not_named_as_two_or_more_distinct_labels_and_directories_are_refused_before_any_is_read(
    capsys, arguments, refusal
):
    assert refusal in _refusal(capsys, *arguments)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
