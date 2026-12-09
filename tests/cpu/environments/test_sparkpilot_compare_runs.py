#!/usr/bin/env python
"""The SparkPilot run comparison: importing it loads no Halo or Modal module. Run directories as the launcher leaves
them are laid side by side with each report copied unchanged and each run's rows weighed against the first run's by
their fixed samples; a run directory the comparison cannot read, or runs that played another environment, sampling,
rows or prompts, are refused naming both runs and what differs."""

import json
import re
import textwrap

import pytest

from scripts.environments.sparkpilot import compare_runs
from scripts.environments.sparkpilot.compare_runs import (
    build_comparison,
    format_comparison,
    read_run,
    reject_incomparable_runs,
)
from scripts.environments.sparkpilot.episode_run import ACCEPTANCE_SCRIPT
from tests.common.repo import probe_findings

MODULE = "scripts.environments.sparkpilot.compare_runs"
LOADED_MARKER = "COMPARE_LOADED:"
# The modules importing the command adds beyond the standard library.
PROBE = textwrap.dedent(
    f"""
    import sys

    before = set(sys.modules)
    import {MODULE}
    loaded = set(sys.modules) - before
    beyond = sorted(name for name in loaded if name.partition(".")[0] not in sys.stdlib_module_names)
    print({LOADED_MARKER!r} + "|".join(beyond))
    """
)
REMEDY = "play the runs again from one --commit with the same launcher flags, those naming the model aside"
RECORD = {
    "commit": "0123456789abcdef0123456789abcdef01234567",
    "policy": "served",
    "model": "org/base",
    "model_volume": None,
    "chat_template": "jinja-templates/nemotron/nemotron-3.5-lightning.jinja",
    "finished": True,
    "acceptance_error": None,
}
TOOLS = [{"type": "function", "function": {"name": "rerun", "description": "Rerun the job.", "parameters": {}}}]
SAMPLING = {"backend": "vllm", "temperature": 0.7, "top_p": 0.95, "max_tokens": 4096}
CHECKPOINT_MODEL = "sparkpilot-sft/checkpoints/run/checkpoint-5"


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


def _episode(row_id, fixed, *, sample=0, group="agg_skew", objective=0.0):
    return {"id": row_id, "group": group, "sample_index": sample, "fixed": fixed, "objective": objective}


def _totals(episodes):
    """A slice of the totals acceptance.py reports, in its order."""
    objectives = [episode["objective"] for episode in episodes]
    return {
        "episodes": len(episodes),
        "closed_loop": len(episodes),
        "fixed": sum(episode["fixed"] for episode in episodes),
        "mean_objective": None if None in objectives else sum(objectives) / len(objectives),
    }


def _report(episodes):
    groups = sorted({episode["group"] for episode in episodes})
    return {
        "env_kwargs": {"backend": "replay"},
        "totals": _totals(episodes),
        "by_group": {group: _totals([each for each in episodes if each["group"] == group]) for group in groups},
        "episodes": [{key: episode[key] for key in ("id", "group", "sample_index", "fixed")} for episode in episodes],
    }


def _write_run(directory, episodes, *, meta=None, record=None, prompts=None, unrecorded=()):
    """A run directory as the launcher leaves it: its run record, the report on ``episodes`` and their trajectories,
    each episode's task its own unless ``prompts`` gives another, and no messages for the rows of ``unrecorded``."""
    lines = [_served_meta() if meta is None else meta]
    for index, episode in enumerate(episodes):
        line = {key: episode[key] for key in ("id", "group", "sample_index")} | {"type": "episode", "index": index}
        task = (prompts or {}).get(episode["id"], f"Fix the job of row {episode['id']}.")
        if episode["id"] not in unrecorded:
            line["messages"] = [{"role": "user", "content": task}, {"role": "assistant", "content": "Fixed."}]
        lines.append(line)
    directory.mkdir(parents=True)
    (directory / "trajectories.jsonl").write_text("".join(f"{json.dumps(line)}\n" for line in lines), encoding="utf-8")
    (directory / "report.json").write_text(json.dumps(_report(episodes)), encoding="utf-8")
    (directory / "run.json").write_text(json.dumps(RECORD | (record or {})), encoding="utf-8")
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
    """The error the command exits 2 with on ``arguments``."""
    with pytest.raises(SystemExit) as exited:
        compare_runs.main(list(arguments))
    assert exited.value.code == 2
    return capsys.readouterr().err


def test_importing_the_command_loads_only_the_standard_library_and_its_own_package():
    loaded = probe_findings(PROBE, LOADED_MARKER)
    assert {MODULE, "scripts.environments.sparkpilot.episode_run"} <= set(loaded), loaded
    foreign = [name for name in loaded if name != "scripts" and not name.startswith("scripts.")]
    assert not foreign, f"importing {MODULE} loads {foreign}: it runs on a host with no torch and no Modal"


def test_runs_of_the_same_rows_are_compared_with_the_first_and_their_reports_copied_unchanged(tmp_path, capsys):
    """The checkpoint is served under another name than the Hub model, which its rollout config records: that alone
    is no difference in sampling."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(
        tmp_path / "sft",
        SFT,
        meta=_served_meta(CHECKPOINT_MODEL),
        record={"model": "/checkpoints/run/checkpoint-5", "model_volume": "sparkpilot-sft", "chat_template": None},
    )
    output = tmp_path / "comparison.json"
    assert compare_runs.main([f"base={base}", f"sft={sft}", "--output_path", str(output)]) == 0
    comparison = json.loads(output.read_text(encoding="utf-8"))
    assert capsys.readouterr().out == f"{format_comparison(comparison)}\n"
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
        "commit": RECORD["commit"],
        "model_volume": None,
        "chat_template": "jinja-templates/nemotron/nemotron-3.5-lightning.jinja",
        "policy": "served",
        "model": "org/base",
        "sampling": {"backend": "vllm", "temperature": 0.7, "top_p": 0.95, "max_tokens": 4096},
        "totals": base_report["totals"],
        "by_group": base_report["by_group"],
        "versus_reference": None,
    }
    checkpoint = comparison["runs"]["sft"]
    assert (checkpoint["model"], checkpoint["model_volume"], checkpoint["chat_template"]) == (
        CHECKPOINT_MODEL,
        "sparkpilot-sft",
        None,
    )
    assert checkpoint["sampling"] == comparison["runs"]["base"]["sampling"]
    assert checkpoint["by_group"] == json.loads((sft / "report.json").read_text(encoding="utf-8"))["by_group"]
    assert checkpoint["versus_reference"] == {
        "better": 1,
        "same": 2,
        "worse": 0,
        "better_ids": ["b"],
        "worse_ids": [],
    }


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
    assert comparison["runs"]["sft"]["versus_reference"] == {
        "better": 1,
        "same": 1,
        "worse": 1,
        "better_ids": ["a"],
        "worse_ids": ["b"],
    }


def test_a_scripted_run_beside_served_ones_names_its_policy_and_no_model_and_no_sampling(tmp_path):
    """A scripted meta line holds no sampling a turn read, though older ones recorded a rollout config of their own."""
    rules = _write_run(
        tmp_path / "rules",
        BASE,
        meta=_scripted_meta(rollout={**SAMPLING, "temperature": 1.0, "model_name": None}),
        record={"policy": "scripted", "model": None, "chat_template": None},
    )
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT, meta=_served_meta(CHECKPOINT_MODEL))
    runs = [read_run("rules", rules), read_run("base", base), read_run("sft", sft)]
    reject_incomparable_runs(runs)
    compared = build_comparison(runs)["runs"]
    assert (compared["rules"]["policy"], compared["rules"]["model"], compared["rules"]["sampling"]) == (
        "scripted:rules",
        None,
        None,
    )
    assert [compared[label]["policy"] for label in ("base", "sft")] == ["served", "served"]
    assert compared["base"]["versus_reference"] == {
        "better": 0,
        "same": 3,
        "worse": 0,
        "better_ids": [],
        "worse_ids": [],
    }


def test_served_runs_beside_a_scripted_reference_are_held_to_the_first_served_runs_sampling(tmp_path, capsys):
    rules = _write_run(tmp_path / "rules", BASE, meta=_scripted_meta(), record={"policy": "scripted"})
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
    ],
)
def test_runs_of_another_environment_are_refused_naming_both_runs_and_the_field(tmp_path, capsys, field, value, shown):
    """The system prompt and the tools are named, not shown."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT, meta=_served_meta(**{field: value}))
    output = tmp_path / "comparison.json"
    error = _refusal(capsys, f"base={base}", f"sft={sft}", "--output_path", str(output))
    assert f"error: the runs are not comparable:\n  base and sft differ in {field}{shown}\n{REMEDY}\n" in error
    assert not output.exists()


def test_runs_sampled_with_other_settings_are_refused_naming_each_setting_and_both_values(tmp_path, capsys):
    base = _write_run(tmp_path / "base", BASE)
    rollout = {**SAMPLING, "temperature": 0.2, "min_p": 0.1, "model_name": CHECKPOINT_MODEL}
    sft = _write_run(tmp_path / "sft", SFT, meta=_served_meta(CHECKPOINT_MODEL, rollout=rollout))
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert "  base and sft differ in the sampling setting temperature: base 0.7, sft 0.2\n" in error
    assert "  base and sft differ in the sampling setting min_p: base null, sft 0.1\n" in error
    assert "model_name" not in error


def test_runs_that_played_other_rows_are_refused_with_the_count_only_each_played_and_example_ids(tmp_path, capsys):
    base = _write_run(tmp_path / "base", BASE)
    others = [*SFT[:2], _episode("e", False), _episode("d", False), _episode("f", True), _episode("g", False)]
    sft = _write_run(tmp_path / "sft", others)
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    rows = "base and sft play other rows: base alone plays 1 episodes, such as c; sft alone 4, such as d, e, f"
    assert f"  {rows}\n" in error


def test_a_run_with_an_episode_that_names_no_row_is_refused(tmp_path, capsys):
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", [*SFT[:2], _episode(None, False, group="collect_big")])
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert "  sft holds 1 episodes with no row id\n" in error
    assert "play other rows" not in error


def test_runs_whose_tasks_differ_on_a_row_both_recorded_are_refused(tmp_path, capsys):
    """Row c is not recorded in the second run, so its prompt goes unread there."""
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT, prompts={"b": "Fix another job.", "c": "Fix a third."}, unrecorded={"c"})
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert "  the prompts of base and sft differ in 1 episodes, such as b\n" in error


def test_the_table_has_a_column_per_run_and_fits_120_columns_with_a_long_model_name(tmp_path):
    long_name = "sparkpilot-sft/checkpoints/nemotron-3.5-lightning-base-sparkpilot-sft-full/checkpoint-12000"
    unknown = [*SFT[:2], _episode("c", False, group="collect_big", objective=None)]
    runs = [
        read_run("base", _write_run(tmp_path / "base", BASE)),
        read_run("sft", _write_run(tmp_path / "sft", unknown, meta=_served_meta(long_name))),
    ]
    text = format_comparison(build_comparison(runs))
    lines = text.splitlines()
    assert max(len(line) for line in lines) <= 120, text
    assert lines[:9] == [
        '3 rows, 3 episodes per run: sparkpilot, max_turns 10, num_samples 1, env_kwargs {"backend": "replay"}',
        "reference: base",
        "",
        "base  policy served",
        "      model  org/base",
        "      commit 0123456789ab",
        "sft   policy served",
        f"      model  {long_name}",
        "      commit 0123456789ab",
    ]
    table = {cells[0]: cells[1:] for cells in (re.split(r" {2,}", line.strip()) for line in lines[10:])}
    assert list(table) == [
        "base",
        "episodes",
        "closed_loop",
        "fixed",
        "mean_objective",
        "agg_skew fixed",
        "agg_skew mean_objective",
        "collect_big fixed",
        "collect_big mean_objective",
        "versus base",
    ]
    assert table["base"] == ["sft"]
    assert table["fixed"] == ["1", "2"]
    assert table["mean_objective"] == ["0.3000", "n/a"]
    assert table["agg_skew fixed"] == ["1/2", "2/2"]
    assert table["agg_skew mean_objective"] == ["0.4500", "0.7500"]
    assert table["collect_big mean_objective"] == ["0.0000", "n/a"]
    assert table["versus base"] == ["n/a", "better 1, same 2, worse 0"]


def test_the_comparison_is_written_only_to_a_new_file(tmp_path, capsys):
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    output = tmp_path / "comparison.json"
    output.write_text("another comparison\n", encoding="utf-8")
    error = _refusal(capsys, f"base={base}", f"sft={sft}", "--output_path", str(output))
    assert f"--output_path {output} already exists: name a new file" in error
    assert output.read_text(encoding="utf-8") == "another comparison\n"


def _unfinish(directory):
    (directory / "run.json").write_text(json.dumps(RECORD | {"finished": False}), encoding="utf-8")


def _fail_the_check(directory):
    (directory / "run.json").write_text(json.dumps(RECORD | {"acceptance_error": "exited with 1"}), encoding="utf-8")


def _edit_report(edit):
    def prepare(directory):
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        edit(report)
        (directory / "report.json").write_text(json.dumps(report), encoding="utf-8")

    return prepare


def _drop_the_meta_line(directory):
    lines = (directory / "trajectories.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (directory / "trajectories.jsonl").write_text("".join(lines[1:]), encoding="utf-8")


def _drop_the_report(directory):
    (directory / "report.json").unlink()


OLDER_REPORT = (
    f"report.json holds no totals mean_objective or no by_group, so an older {ACCEPTANCE_SCRIPT} wrote it: run "
    f"{ACCEPTANCE_SCRIPT} again on that run's trajectories.jsonl and write its report over report.json"
)


@pytest.mark.parametrize(
    ("prepare", "refusal"),
    [
        (_unfinish, "run.json records a run that did not finish; play it again in a new directory"),
        (_fail_the_check, "run.json records that the acceptance check wrote no report; play the run again"),
        (_edit_report(lambda report: report["totals"].pop("mean_objective")), OLDER_REPORT),
        (_edit_report(lambda report: report.pop("by_group")), OLDER_REPORT),
        (
            _edit_report(lambda report: report["episodes"].pop()),
            "report.json reports other episodes than trajectories.jsonl holds: run",
        ),
        (_drop_the_meta_line, "trajectories.jsonl does not open with a meta line"),
        (_drop_the_report, "holds no report.json: pass the --output_dir of a finished modal_episodes.py run"),
    ],
    ids=["unfinished", "check failed", "no mean_objective", "no by_group", "other episodes", "no meta", "no report"],
)
def test_a_run_directory_the_comparison_cannot_read_is_refused_naming_it(tmp_path, capsys, prepare, refusal):
    base = _write_run(tmp_path / "base", BASE)
    sft = _write_run(tmp_path / "sft", SFT)
    prepare(sft)
    error = _refusal(capsys, f"base={base}", f"sft={sft}")
    assert f"error: sft={sft}" in error
    assert refusal in error


@pytest.mark.parametrize(
    ("arguments", "refusal"),
    [
        (["base=runs/base"], "one run named: name two or more, the first the reference"),
        (["base=runs/a", "sft=runs/b", "base=runs/c"], "label base names more than one run"),
        (["base=runs/base", "runs/sft"], "'runs/sft': name a run as <label>=<run dir>"),
        (["base=runs/base", "=runs/sft"], "'=runs/sft': name a run as <label>=<run dir>"),
        (["base=runs/base", "sft="], "'sft=': name a run as <label>=<run dir>"),
    ],
)
def test_runs_not_named_as_two_or_more_distinct_labels_are_refused_before_any_is_read(capsys, arguments, refusal):
    assert refusal in _refusal(capsys, *arguments)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
