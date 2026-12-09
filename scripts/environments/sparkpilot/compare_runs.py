#!/usr/bin/env python
"""SparkPilot runs side by side: runs that played the same rows in the same environment, their acceptance reports as
one table and one JSON comparison, and each run's fixed samples per row against the first run's. It reads the files a
run of modal_episodes.py leaves in its output directory, recomputes no metric and imports no Halo module, so it runs
on any host. Usage, from the repository root:

    python -m scripts.environments.sparkpilot.compare_runs base=<run dir> sft=<run dir> [<label>=<run dir> ...] \\
        [--output_path <file>]
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.environments.sparkpilot.episode_run import ACCEPTANCE_SCRIPT, REPORT_FILE, RUN_FILE, TRAJECTORIES_FILE

# The meta-line fields of the environment every run must share with the first.
_ENVIRONMENT_FIELDS = ("env_type", "max_turns", "num_samples", "system_prompt", "tools", "env_kwargs")
# Row ids a refusal names as examples, at most.
_EXAMPLE_IDS = 3
_REMEDY = "play the runs again from one --commit with the same launcher flags, those naming the model aside"


@dataclass(frozen=True)
class Run:
    """A finished run as its output directory holds it: its run record, its acceptance report, and the meta line and
    episode lines of its trajectories."""

    label: str
    directory: Path
    record: dict[str, Any]
    report: dict[str, Any]
    meta: dict[str, Any]
    episodes: list[dict[str, Any]]


def read_run(label: str, directory: Path) -> Run:
    """The finished run ``directory`` holds, named ``label``. Raises ValueError when the directory lacks a file a run
    leaves, its run record shows a run that did not finish or whose check wrote no report, its report predates the
    totals a comparison reads or reports other episodes than its trajectories hold, or its trajectories open with no
    meta line."""
    named = f"{label}={directory}"
    if missing := [name for name in (RUN_FILE, REPORT_FILE, TRAJECTORIES_FILE) if not (directory / name).is_file()]:
        raise ValueError(
            f"{named} holds no {', '.join(missing)}: pass the --output_dir of a finished modal_episodes.py run"
        )
    record = json.loads((directory / RUN_FILE).read_text(encoding="utf-8"))
    if record.get("finished") is not True:
        raise ValueError(f"{named}: {RUN_FILE} records a run that did not finish; play it again in a new directory")
    if record.get("acceptance_error") is not None:
        raise ValueError(
            f"{named}: {RUN_FILE} records that the acceptance check wrote no report; play the run again in a new "
            f"directory"
        )
    rewrite = (
        f"run {ACCEPTANCE_SCRIPT} again on that run's {TRAJECTORIES_FILE} and write its report over {REPORT_FILE}"
    )
    report = json.loads((directory / REPORT_FILE).read_text(encoding="utf-8"))
    if "mean_objective" not in report.get("totals", {}) or "by_group" not in report:
        raise ValueError(
            f"{named}: {REPORT_FILE} holds no totals mean_objective or no by_group, so an older {ACCEPTANCE_SCRIPT} "
            f"wrote it: {rewrite}"
        )
    lines = (directory / TRAJECTORIES_FILE).read_text(encoding="utf-8").splitlines()
    meta = json.loads(lines[0]) if lines else {}
    if meta.get("type") != "meta":
        raise ValueError(f"{named}: {TRAJECTORIES_FILE} does not open with a meta line: pass a run's own trajectories")
    episodes = [json.loads(line) for line in lines[1:]]
    reported = [(episode.get("id"), episode.get("sample_index")) for episode in report.get("episodes", [])]
    if reported != [(episode.get("id"), episode.get("sample_index")) for episode in episodes]:
        raise ValueError(f"{named}: {REPORT_FILE} reports other episodes than {TRAJECTORIES_FILE} holds: {rewrite}")
    return Run(label, directory, record, report, meta, episodes)


def _sampling(meta: Mapping[str, Any]) -> dict[str, Any] | None:
    """A served run's sampling settings: its rollout config less the served name, which differs by model. None for a
    scripted run, whose turns no sampling reaches, and a run whose meta line records none."""
    rollout = meta.get("rollout")
    if meta.get("policy") == "scripted" or rollout is None:
        return None
    return {key: value for key, value in rollout.items() if key != "model_name"}


def _prompt(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages an episode opens with, before its first assistant turn: the system prompt, if any, and the task."""
    return list(itertools.takewhile(lambda message: message.get("role") != "assistant", messages))


def _examples(keys: Iterable[tuple[Any, Any]]) -> str:
    """A few of the row ids among the ``(id, sample_index)`` ``keys``, for a refusal to name."""
    ids = sorted({str(row_id) for row_id, _ in keys})[:_EXAMPLE_IDS]
    return f", such as {', '.join(ids)}" if ids else ""


def _episode_differences(reference: Run, run: Run) -> list[str]:
    """How the episodes of ``run`` differ from those of ``reference``: in the rows and samples played, and in the
    prompt of an episode both recorded."""
    ours = {(episode["id"], episode.get("sample_index")): episode for episode in reference.episodes}
    theirs = {(episode["id"], episode.get("sample_index")): episode for episode in run.episodes}
    differences = []
    only_ours, only_theirs = ours.keys() - theirs.keys(), theirs.keys() - ours.keys()
    if only_ours or only_theirs:
        differences.append(
            f"{reference.label} and {run.label} play other rows: {reference.label} alone plays {len(only_ours)} "
            f"episodes{_examples(only_ours)}; {run.label} alone {len(only_theirs)}{_examples(only_theirs)}"
        )
    recorded = [key for key in ours.keys() & theirs.keys() if "messages" in ours[key] and "messages" in theirs[key]]
    if changed := [key for key in recorded if _prompt(ours[key]["messages"]) != _prompt(theirs[key]["messages"])]:
        differences.append(
            f"the prompts of {reference.label} and {run.label} differ in {len(changed)} episodes{_examples(changed)}"
        )
    return differences


def reject_incomparable_runs(runs: Sequence[Run]) -> None:
    """Raises ValueError unless every run played what the first did: the same environment, its _ENVIRONMENT_FIELDS
    alike; the same sampling settings among the runs a model played; the same rows and samples, every episode naming
    its row; and the same prompt in each episode two runs both recorded."""
    reference, *others = runs
    differences = []
    for run in others:
        for field in _ENVIRONMENT_FIELDS:
            ours, theirs = reference.meta.get(field), run.meta.get(field)
            if ours != theirs:
                # The system prompt and the tools are too long to show.
                shown = (
                    ""
                    if field in ("system_prompt", "tools")
                    else f": {reference.label} {json.dumps(ours)}, {run.label} {json.dumps(theirs)}"
                )
                differences.append(f"{reference.label} and {run.label} differ in {field}{shown}")
    sampled = [(run, sampling) for run in runs if (sampling := _sampling(run.meta)) is not None]
    if sampled:
        (first, ours), *later = sampled
        for run, theirs in later:
            differences += [
                f"{first.label} and {run.label} differ in the sampling setting {key}: {first.label} "
                f"{json.dumps(ours.get(key))}, {run.label} {json.dumps(theirs.get(key))}"
                for key in dict.fromkeys([*ours, *theirs])
                if ours.get(key) != theirs.get(key)
            ]
    unnamed = {
        run.label: count for run in runs if (count := sum(episode.get("id") is None for episode in run.episodes))
    }
    differences += [f"{label} holds {count} episodes with no row id" for label, count in unnamed.items()]
    if not unnamed:
        for run in others:
            differences += _episode_differences(reference, run)
    if differences:
        raise ValueError("the runs are not comparable:\n" + "".join(f"  {line}\n" for line in differences) + _REMEDY)


def _fixed_per_row(run: Run) -> dict[Any, int]:
    """How many samples of each row ``run`` fixed, by row id, from its report."""
    fixed: dict[Any, int] = {}
    for episode in run.report["episodes"]:
        fixed[episode["id"]] = fixed.get(episode["id"], 0) + bool(episode["fixed"])
    return fixed


def _versus(reference: Mapping[Any, int], fixed: Mapping[Any, int]) -> dict[str, Any]:
    """How many rows ``fixed`` holds more, as many and fewer fixed samples of than ``reference``, and which."""
    better = sorted(row for row in reference if fixed[row] > reference[row])
    worse = sorted(row for row in reference if fixed[row] < reference[row])
    same = len(reference) - len(better) - len(worse)
    return {"better": len(better), "same": same, "worse": len(worse), "better_ids": better, "worse_ids": worse}


def build_comparison(runs: Sequence[Run]) -> dict[str, Any]:
    """The comparison of ``runs``, which ``reject_incomparable_runs`` passed, the first the reference: the environment
    and rows they share, and by label each run's directory, commit, policy, model, sampling settings, totals and
    totals by group as its report holds them, and, for each run past the first, how many rows it fixed in more, as many
    or fewer samples than the reference."""
    reference = runs[0]
    reference_fixed = _fixed_per_row(reference)
    return {
        "reference": reference.label,
        "environment": {
            key: reference.meta.get(key) for key in ("env_type", "max_turns", "num_samples", "env_kwargs")
        },
        "rows": {
            "ids": len({episode["id"] for episode in reference.episodes}),
            "episodes_per_run": len(reference.episodes),
        },
        "runs": {
            run.label: {
                "directory": str(run.directory),
                "commit": run.record.get("commit"),
                "model_volume": run.record.get("model_volume"),
                "chat_template": run.record.get("chat_template"),
                "policy": (
                    f"scripted:{run.meta.get('scripted_policy')}" if run.meta.get("policy") == "scripted" else "served"
                ),
                "model": run.meta.get("model"),
                "sampling": _sampling(run.meta),
                "totals": run.report["totals"],
                "by_group": run.report["by_group"],
                "versus_reference": None if run is reference else _versus(reference_fixed, _fixed_per_row(run)),
            }
            for run in runs
        },
    }


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def format_comparison(comparison: Mapping[str, Any]) -> str:
    """``comparison`` as plain text: the environment and rows the runs share, each run's policy, model and commit, and
    a table with a column per run of its totals in its report's order, each group's fixed episodes and mean objective,
    and how its rows compare with the reference's."""
    runs = comparison["runs"]
    reference, environment, rows = comparison["reference"], comparison["environment"], comparison["rows"]
    lines = [
        f"{rows['ids']} rows, {rows['episodes_per_run']} episodes per run: {environment['env_type']}, max_turns "
        f"{environment['max_turns']}, num_samples {environment['num_samples']}, env_kwargs "
        f"{json.dumps(environment['env_kwargs'])}",
        f"reference: {reference}",
        "",
    ]
    width = max(len(label) for label in runs)
    for label, run in runs.items():
        lines += [
            f"{label:<{width}}  policy {run['policy']}",
            f"{'':<{width}}  model  {_cell(run['model'])}",
            f"{'':<{width}}  commit {_cell(run['commit'])[:12]}",
        ]
    table = [("", list(runs))]
    for key in dict.fromkeys(key for run in runs.values() for key in run["totals"]):
        table.append((key, [_cell(run["totals"].get(key)) for run in runs.values()]))
    for group in sorted({group for run in runs.values() for group in run["by_group"]}):
        totals = [run["by_group"].get(group) for run in runs.values()]
        table += [
            (f"{group} fixed", [_cell(each and f"{each['fixed']}/{each['episodes']}") for each in totals]),
            (f"{group} mean_objective", [_cell(each and each["mean_objective"]) for each in totals]),
        ]
    counts = [
        versus and f"better {versus['better']}, same {versus['same']}, worse {versus['worse']}"
        for versus in (run["versus_reference"] for run in runs.values())
    ]
    table.append((f"versus {reference}", [_cell(count) for count in counts]))
    name_width = max(len(name) for name, _ in table)
    widths = [max(len(cells[column]) for _, cells in table) for column in range(len(runs))]
    lines.append("")
    for name, cells in table:
        aligned = [cell.rjust(cell_width) for cell, cell_width in zip(cells, widths, strict=True)]
        lines.append("  ".join([name.ljust(name_width), *aligned]).rstrip())
    return "\n".join(lines)


def _label_and_directory(text: str) -> tuple[str, Path]:
    """A run argument, ``<label>=<run dir>``, as its label and directory."""
    label, separator, directory = text.partition("=")
    if not (label and separator and directory):
        raise argparse.ArgumentTypeError(f"{text!r}: name a run as <label>=<run dir>")
    return label, Path(directory)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command's arguments, its runs read from their directories. Exits through the parser's error on fewer than
    two runs, a label given twice, an --output_path that exists, or a run ``read_run`` or runs
    ``reject_incomparable_runs`` refuses."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "runs",
        nargs="+",
        type=_label_and_directory,
        metavar="<label>=<run dir>",
        help="Two or more runs, each a label and the --output_dir modal_episodes.py wrote it to; the first is the "
        "reference the others are compared with.",
    )
    parser.add_argument("--output_path", type=Path, help="A new file to write the comparison to as JSON as well.")
    args = parser.parse_args(argv)
    labels = [label for label, _ in args.runs]
    if len(labels) < 2:
        parser.error("one run named: name two or more, the first the reference")
    if repeated := sorted({label for label in labels if labels.count(label) > 1}):
        parser.error(f"label {', '.join(repeated)} names more than one run: give each run a label of its own")
    if args.output_path is not None and args.output_path.exists():
        parser.error(f"--output_path {args.output_path} already exists: name a new file")
    try:
        args.runs = [read_run(label, directory) for label, directory in args.runs]
        reject_incomparable_runs(args.runs)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return args


def main(argv: list[str] | None = None) -> int:
    """0 once the comparison of the runs named is printed and, under --output_path, written there as JSON."""
    args = parse_args(argv)
    comparison = build_comparison(args.runs)
    print(format_comparison(comparison))
    if args.output_path is not None:
        # Created exclusively, so a file written there since the check above is never overwritten.
        with args.output_path.open("x", encoding="utf-8") as file:
            file.write(f"{json.dumps(comparison, indent=2)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
