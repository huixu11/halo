#!/usr/bin/env python
"""SparkPilot runs side by side: the acceptance reports of runs that played the same rows in the same environment, as
one table and one JSON comparison, with each run's rows, and its start cells under a sign test, weighed against the
first run's by their fixed samples, and as one HTML page with each row's episodes. It reads the directories
modal_episodes.py leaves and imports no Halo module, so it runs on any host. The table and the JSON recompute no metric;
dashboard.py builds the page. Usage, from the repository root:

    python -m scripts.environments.sparkpilot.compare_runs base=<run dir> sft=<run dir> [<label>=<run dir> ...] \\
        [--output_path <file>] [--dashboard_path <file>] [--allow_different_commits]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import shlex
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.environments.sparkpilot.dashboard import build_dashboard
from scripts.environments.sparkpilot.episode_run import (
    ACCEPTANCE_SCRIPT,
    REPORT_FILE,
    RUN_FILE,
    TRAJECTORIES_FILE,
    resolve_serve_settings,
)
from scripts.environments.sparkpilot.run_facts import (
    count_scored,
    has_other_commits,
    is_scored,
    sorted_groups,
    split_prompt,
)

# The meta-line fields of the environment every run must share with the first.
_ENVIRONMENT_FIELDS = ("env_type", "max_turns", "num_samples", "system_prompt", "tools", "env_kwargs")
# Of those, the ones too long to show in a refusal or in the comparison's environment.
_LONG_ENVIRONMENT_FIELDS = frozenset({"system_prompt", "tools"})
# The totals over a run and over each of its groups that the table reads by name, with the types each takes.
_TABLE_TOTALS = {"episodes": int, "judged": int, "invalid": int, "fixed": int, "mean_objective": int | float | None}
# The start cell a row id, its spark_job_id, opens with: <job>|<cell_id>, ahead of the starting run's other fields.
_START_CELL = re.compile(r"[^|]+\|[^|]+(?=\|)")
# Row ids a refusal names as examples, at most.
_EXAMPLE_IDS = 3
# The characters of a commit's hash the text shows.
_COMMIT_CHARS = 12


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


def _read_text(named: str, path: Path, remedy: str) -> str:
    """The text of ``path``, a file of the run ``named``. Raises ValueError naming both and ``remedy`` when it cannot be
    read or is not UTF-8."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"{named}: {path.name} cannot be read as UTF-8 text ({error}): {remedy}") from None


def _parse_object(named: str, where: str, text: str, remedy: str) -> dict[str, Any]:
    """The JSON object ``text``, read from ``where`` in the run ``named``, holds. Raises ValueError naming both and
    ``remedy`` when it is not valid JSON or holds no object."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{named}: {where} is not valid JSON ({error}): {remedy}") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"{named}: {where} holds no JSON object: {remedy}")
    return parsed


def _key(episode: Mapping[str, Any]) -> tuple[Any, Any]:
    """The row and the sample an episode played, which pair it with another run's episode."""
    return episode.get("id"), episode.get("sample_index")


def _examples(keys: Iterable[tuple[Any, Any]]) -> str:
    """A few of the row ids among the ``(id, sample_index)`` ``keys``, for a refusal to name."""
    ids = sorted({str(row_id) for row_id, _ in keys})[:_EXAMPLE_IDS]
    return f", such as {', '.join(ids)}" if ids else ""


def _is_served(meta: Mapping[str, Any]) -> bool:
    """Whether the run whose meta line is ``meta`` played a served model, not the scripted policy."""
    return meta.get("policy") != "scripted"


def read_run(label: str, directory: Path) -> Run:
    """The finished run ``directory`` holds, named ``label``. Raises ValueError naming the run, the file and a remedy
    when a file the run leaves is missing, is no UTF-8 JSON or lacks what the comparison reads, each of
    _ENVIRONMENT_FIELDS in the meta line included; when its run record shows a run that did not finish, whose server
    exited before its episodes ended or whose check wrote no report; when an episode names no row id or sample index,
    gives a row id that opens with no start cell, ``_START_CELL``, or plays a sample another already played; and when
    its report reports other episodes than its trajectories hold: other samples, or a sample recorded or rewarded
    otherwise."""
    named = f"{label}={directory}"
    unfinished = "pass the --output_dir of a finished modal_episodes.py run"
    replay = "play the run again in a new directory"
    rewrite = (
        f"run {ACCEPTANCE_SCRIPT}, which needs the Halo image, on that run's {TRAJECTORIES_FILE} with --output_path "
        f"naming its {REPORT_FILE}"
    )
    if not (directory / RUN_FILE).is_file():
        raise ValueError(f"{named} holds no {RUN_FILE}: {unfinished}")
    record = _parse_object(named, RUN_FILE, _read_text(named, directory / RUN_FILE, replay), replay)
    if record.get("finished") is not True:
        raise ValueError(f"{named}: {RUN_FILE} records a run that did not finish: {replay}")
    if record.get("server_exit_code") is not None:
        raise ValueError(
            f"{named}: {RUN_FILE} records that the vLLM server exited with {record['server_exit_code']} before the "
            f"episodes ended, so the requests after that went unanswered: {replay}"
        )
    if record.get("acceptance_error") is not None:
        raise ValueError(f"{named}: {RUN_FILE} records that the acceptance check wrote no report: {replay}")
    if not isinstance(record.get("commit"), str):
        raise ValueError(f"{named}: {RUN_FILE} records no commit: {replay}")
    if missing := [name for name in (REPORT_FILE, TRAJECTORIES_FILE) if not (directory / name).is_file()]:
        raise ValueError(f"{named} holds no {', '.join(missing)}: {unfinished}")

    report = _parse_object(named, REPORT_FILE, _read_text(named, directory / REPORT_FILE, rewrite), rewrite)
    by_group = report.get("by_group")
    totals = [report.get("totals"), *(by_group.values() if isinstance(by_group, dict) else [None])]
    if not all(
        isinstance(each, dict)
        and all(key in each and isinstance(each[key], kind) for key, kind in _TABLE_TOTALS.items())
        for each in totals
    ):
        raise ValueError(
            f"{named}: {REPORT_FILE} holds no totals with {', '.join(_TABLE_TOTALS)} over the run and over each group "
            f"in by_group, as {ACCEPTANCE_SCRIPT} reports them: {rewrite}"
        )
    reported = report.get("episodes")
    if not isinstance(reported, list) or not all(
        isinstance(episode, dict)
        and episode.keys() >= {"id", "group", "sample_index", "judged"}
        and isinstance(episode.get("recorded"), bool)
        and isinstance(episode.get("fixed"), bool)
        and (
            episode["judged"] is None
            or isinstance(episode["judged"], dict)
            and episode["judged"].keys() >= {"invalid", "reward", "objective"}
        )
        for episode in reported
    ):
        raise ValueError(
            f"{named}: {REPORT_FILE} holds no list of episodes, each with its id, group, sample_index, recorded, "
            f"fixed and judged, as {ACCEPTANCE_SCRIPT} reports them: {rewrite}"
        )

    lines = _read_text(named, directory / TRAJECTORIES_FILE, replay).splitlines()
    parsed = [
        _parse_object(named, f"{TRAJECTORIES_FILE} line {number}", line, replay)
        for number, line in enumerate(lines, 1)
    ]
    if not parsed or parsed[0].get("type") != "meta":
        raise ValueError(f"{named}: {TRAJECTORIES_FILE} does not open with a meta line: pass a run's own trajectories")
    meta, *episodes = parsed
    if missing := [field for field in _ENVIRONMENT_FIELDS if field not in meta]:
        raise ValueError(
            f"{named}: {TRAJECTORIES_FILE} opens with a meta line that records no {', '.join(missing)}, which the runs "
            f"compared must share: {replay}"
        )
    if _is_served(meta):
        if not isinstance(meta.get("rollout"), dict):
            raise ValueError(
                f"{named}: {TRAJECTORIES_FILE} opens with a served run's meta line holding no rollout config, which "
                f"eval_env.py records: {replay}"
            )
        command = record.get("serve_command")
        if not (isinstance(command, list) and all(isinstance(part, str) for part in command)):
            raise ValueError(
                f"{named}: {RUN_FILE} records no serve_command, which a served run's record holds: {replay}"
            )
    if unpaired := sum(
        not (isinstance(episode.get("id"), str | int | float) and isinstance(episode.get("sample_index"), int))
        for episode in episodes
    ):
        raise ValueError(
            f"{named}: {TRAJECTORIES_FILE} holds {unpaired} episodes with no row id or sample index to pair them with "
            f"another run's by: {replay}"
        )
    if cellless := [
        _key(episode)
        for episode in episodes
        if not (isinstance(episode["id"], str) and _START_CELL.match(episode["id"]))
    ]:
        raise ValueError(
            f"{named}: {TRAJECTORIES_FILE} holds {len(cellless)} episodes whose row id opens with no start cell, "
            f"<job>|<cell_id>|, as a SparkPilot spark_job_id does{_examples(cellless)}: the comparison weighs runs by "
            f"start cell, so pass a run of SparkPilot rows, whose ids are their spark_job_id"
        )
    if unreadable := sum(
        "messages" in episode
        and not (isinstance(episode["messages"], list) and all(isinstance(each, dict) for each in episode["messages"]))
        for episode in episodes
    ):
        raise ValueError(
            f"{named}: {TRAJECTORIES_FILE} holds {unreadable} episodes whose messages are no list of objects: {replay}"
        )
    keys = [_key(episode) for episode in episodes]
    if repeated := [key for key, count in collections.Counter(keys).items() if count > 1]:
        raise ValueError(
            f"{named}: {TRAJECTORIES_FILE} plays {len(repeated)} samples of a row more than once{_examples(repeated)}: "
            f"{replay}"
        )
    if [_key(episode) for episode in reported] != keys or any(
        episode["recorded"] != ("messages" in line)
        or episode["judged"] is not None
        and episode["judged"]["reward"] != line.get("reward")
        for episode, line in zip(reported, episodes, strict=True)
    ):
        raise ValueError(f"{named}: {REPORT_FILE} reports other episodes than {TRAJECTORIES_FILE} holds: {rewrite}")
    return Run(label, directory, record, report, meta, episodes)


def _sampling(meta: Mapping[str, Any]) -> dict[str, Any] | None:
    """A served run's sampling settings, from its meta line: its rollout config less the served name, which differs by
    model. None for a scripted run, whose turns no sampling reaches."""
    if not _is_served(meta):
        return None
    return {key: value for key, value in meta["rollout"].items() if key != "model_name"}


def _episode_differences(reference: Run, run: Run) -> list[str]:
    """How the episodes of ``run`` differ from those of ``reference``: in the rows and samples played, and in the
    prompt of an episode both recorded."""
    ours = {_key(episode): episode for episode in reference.episodes}
    theirs = {_key(episode): episode for episode in run.episodes}
    differences = []
    only_ours, only_theirs = ours.keys() - theirs.keys(), theirs.keys() - ours.keys()
    if only_ours or only_theirs:
        differences.append(
            f"{reference.label} and {run.label} play other rows: {reference.label} alone plays {len(only_ours)} "
            f"episodes{_examples(only_ours)}; {run.label} alone {len(only_theirs)}{_examples(only_theirs)}"
        )
    recorded = [key for key in ours.keys() & theirs.keys() if "messages" in ours[key] and "messages" in theirs[key]]
    if changed := [
        key for key in recorded if split_prompt(ours[key]["messages"])[0] != split_prompt(theirs[key]["messages"])[0]
    ]:
        differences.append(
            f"the prompts of {reference.label} and {run.label} differ in {len(changed)} episodes{_examples(changed)}"
        )
    return differences


def reject_incomparable_runs(runs: Sequence[Run], *, allow_different_commits: bool = False) -> None:
    """Raises ValueError unless every run played what the first did: from the same commit, unless
    ``allow_different_commits``; in the same environment, its _ENVIRONMENT_FIELDS alike; on the same rows and samples,
    with the same prompt in each episode two runs both recorded; and, among the runs a model played, with the first
    one's sampling settings and server command, the arguments naming the model aside."""
    reference, *others = runs
    differences = []
    elsewhere = [run for run in others if run.record["commit"] != reference.record["commit"]]
    if not allow_different_commits:
        differences += [
            f"{reference.label} and {run.label} ran from other commits: {reference.label} "
            f"{reference.record['commit'][:_COMMIT_CHARS]}, {run.label} {run.record['commit'][:_COMMIT_CHARS]}"
            for run in elsewhere
        ]
    for run in others:
        for field in _ENVIRONMENT_FIELDS:
            ours, theirs = reference.meta[field], run.meta[field]
            if ours != theirs:
                shown = (
                    ""
                    if field in _LONG_ENVIRONMENT_FIELDS
                    else f": {reference.label} {json.dumps(ours)}, {run.label} {json.dumps(theirs)}"
                )
                differences.append(f"{reference.label} and {run.label} differ in {field}{shown}")
    if served := [run for run in runs if _is_served(run.meta)]:
        first, *later = served
        ours, ours_command = _sampling(first.meta), resolve_serve_settings(first.record["serve_command"])
        for run in later:
            theirs, theirs_command = _sampling(run.meta), resolve_serve_settings(run.record["serve_command"])
            differences += [
                f"{first.label} and {run.label} differ in the sampling setting {key}: {first.label} "
                f"{json.dumps(ours.get(key))}, {run.label} {json.dumps(theirs.get(key))}"
                for key in dict.fromkeys([*ours, *theirs])
                if ours.get(key) != theirs.get(key)
            ]
            if ours_command != theirs_command:
                differences.append(
                    f"{first.label} and {run.label} ran other server commands, the model's path, served name and chat "
                    f"template aside:\n    {first.label} {shlex.join(ours_command)}\n    {run.label} "
                    f"{shlex.join(theirs_command)}"
                )
    for run in others:
        differences += _episode_differences(reference, run)
    if differences:
        remedy = "play the runs again from one --commit with the same launcher flags, those naming the model aside"
        if elsewhere and not allow_different_commits:
            remedy += (
                "; --allow_different_commits accepts runs of other commits, though nothing then compares the "
                "environment's code they ran"
            )
        raise ValueError("the runs are not comparable:\n" + "".join(f"  {line}\n" for line in differences) + remedy)


def _fixed_per_row(run: Run) -> dict[Any, int | None]:
    """How many samples of each row ``run`` fixed, by row id, from its report: None for a row with a sample it left
    unscored, one its report holds no judgment of or that the environment marked invalid."""
    fixed: dict[Any, int | None] = {}
    for episode in run.report["episodes"]:
        row = episode["id"]
        so_far = fixed.get(row, 0)
        fixed[row] = so_far + episode["fixed"] if is_scored(episode) and so_far is not None else None
    return fixed


def _versus(reference: Mapping[Any, int | None], fixed: Mapping[Any, int | None]) -> dict[str, Any]:
    """How many rows ``fixed`` holds more, as many and fewer fixed samples of than ``reference``, among the rows both
    scored in full, how many either left a sample of unscored, and which."""
    scored = {row for row in reference if reference[row] is not None and fixed[row] is not None}
    better = sorted((row for row in scored if fixed[row] > reference[row]), key=str)
    worse = sorted((row for row in scored if fixed[row] < reference[row]), key=str)
    unscored = sorted(reference.keys() - scored, key=str)
    return {
        "better": len(better),
        "same": len(scored) - len(better) - len(worse),
        "worse": len(worse),
        "unscored": len(unscored),
        "better_ids": better,
        "worse_ids": worse,
        "unscored_ids": unscored,
    }


def _fixed_per_start_cell(run: Run) -> tuple[dict[str, int], set[str]]:
    """How many samples of each start cell ``run`` fixed, by the cell, a sample it left unscored counting as not fixed,
    and the cells it left a sample of unscored."""
    fixed: dict[str, int] = {}
    unscored: set[str] = set()
    for episode in run.report["episodes"]:
        cell = _START_CELL.match(episode["id"])[0]
        scored = is_scored(episode)
        fixed[cell] = fixed.get(cell, 0) + (scored and episode["fixed"])
        if not scored:
            unscored.add(cell)
    return fixed, unscored


def _sign_test_p(better: int, worse: int) -> float:
    """The two-sided exact sign test's p of ``better`` against ``worse``: twice the chance of at most the smaller count
    of heads in ``better + worse`` fair coin flips, at most 1, so 1 when both are 0."""
    flips = better + worse
    tail = sum(math.comb(flips, heads) for heads in range(min(better, worse) + 1))
    return min(1.0, 2 * tail / 2**flips)


def _versus_by_start_cell(reference: Run, run: Run) -> dict[str, Any]:
    """How many start cells ``run`` fixed more, as many and fewer samples of than ``reference``, a sample left unscored
    counting as not fixed for the run that left it, and in how many cells either run left one, with the ids of each,
    and ``_sign_test_p`` of the better and worse counts. A start cell's rows share their starting config, so their
    results move together and a sign test over rows would overstate its significance."""
    ours, ours_unscored = _fixed_per_start_cell(reference)
    theirs, theirs_unscored = _fixed_per_start_cell(run)
    better = sorted(cell for cell in ours if theirs[cell] > ours[cell])
    worse = sorted(cell for cell in ours if theirs[cell] < ours[cell])
    unscored = sorted(ours_unscored | theirs_unscored)
    return {
        "better": len(better),
        "same": len(ours) - len(better) - len(worse),
        "worse": len(worse),
        "unscored": len(unscored),
        "sign_test_p": _sign_test_p(len(better), len(worse)),
        "better_ids": better,
        "worse_ids": worse,
        "unscored_ids": unscored,
    }


def build_comparison(runs: Sequence[Run]) -> dict[str, Any]:
    """The comparison of ``runs``, which ``reject_incomparable_runs`` passed, the first the reference: the environment
    and rows they share, and by label each run's directory, commit, policy, model, sampling settings, totals and totals
    by group as its report holds them, and, for each run past the first, how many rows it fixed in more, as many or
    fewer samples than the reference among the rows both scored in full, and how many rows either left unscored, and
    how its start cells compare with the reference's, as ``_versus_by_start_cell`` gives it."""
    reference = runs[0]
    reference_fixed = _fixed_per_row(reference)
    return {
        "reference": reference.label,
        "environment": {
            field: reference.meta[field] for field in _ENVIRONMENT_FIELDS if field not in _LONG_ENVIRONMENT_FIELDS
        },
        "rows": {
            "ids": len({episode["id"] for episode in reference.episodes}),
            "episodes_per_run": len(reference.episodes),
        },
        "runs": {
            run.label: {
                "directory": str(run.directory),
                "commit": run.record["commit"],
                "model_volume": run.record.get("model_volume"),
                "chat_template": run.record.get("chat_template"),
                "dataset": run.record.get("dataset"),
                "policy": "served" if _is_served(run.meta) else f"scripted:{run.meta.get('scripted_policy')}",
                "model": run.meta.get("model"),
                "sampling": _sampling(run.meta),
                "totals": run.report["totals"],
                "by_group": run.report["by_group"],
                "versus_reference": None if run is reference else _versus(reference_fixed, _fixed_per_row(run)),
                "versus_reference_by_start_cell": None if run is reference else _versus_by_start_cell(reference, run),
            }
            for run in runs
        },
    }


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def format_comparison(comparison: Mapping[str, Any]) -> str:
    """``comparison`` as plain text: the environment and rows the runs share, a line when they ran from other commits,
    each run's policy, model, chat template when served, the rows file when one was given, and commit, and a table with
    a column per run of its totals in its report's order, each group's fixed and scored episodes and mean objective,
    and how its rows and its start cells compare with the reference's, the cells with the sign test's p at three
    significant digits."""
    runs = comparison["runs"]
    reference, rows = comparison["reference"], comparison["rows"]
    environment = ", ".join(f"{field} {json.dumps(value)}" for field, value in comparison["environment"].items())
    lines = [
        f"{rows['ids']} rows, {rows['episodes_per_run']} episodes per run: {environment}",
        f"reference: {reference}",
    ]
    if has_other_commits(runs.values()):
        lines.append("the runs ran from other commits: nothing compares the environment's code between them")
    header = []
    for label, run in runs.items():
        fields = {"policy": run["policy"], "model": _cell(run["model"])}
        if run["policy"] == "served":
            fields["template"] = run["chat_template"] or "the model's own"
        if run.get("dataset") is not None:
            fields["rows"] = f"{run['dataset']['path']} ({run['dataset']['sha256'][:_COMMIT_CHARS]})"
        fields["commit"] = run["commit"][:_COMMIT_CHARS]
        header += [(label if index == 0 else "", name, value) for index, (name, value) in enumerate(fields.items())]
    label_width = max(len(label) for label in runs)
    name_width = max(len(name) for _, name, _ in header)
    lines += ["", *(f"{label:<{label_width}}  {name:<{name_width}} {value}" for label, name, value in header)]
    table = [("", list(runs))]
    for key in dict.fromkeys(key for run in runs.values() for key in run["totals"]):
        table.append((key, [_cell(run["totals"].get(key)) for run in runs.values()]))
    for group in sorted_groups(runs.values()):
        totals = [run["by_group"].get(group) for run in runs.values()]
        table += [
            (f"{group} fixed", [_cell(each and f"{each['fixed']}/{each['episodes']}") for each in totals]),
            (f"{group} scored", [_cell(each and f"{count_scored(each)}/{each['episodes']}") for each in totals]),
            (f"{group} mean_objective", [_cell(each and each["mean_objective"]) for each in totals]),
        ]
    counts = [
        versus
        and f"better {versus['better']}, same {versus['same']}, worse {versus['worse']}, unscored {versus['unscored']}"
        for versus in (run["versus_reference"] for run in runs.values())
    ]
    table.append((f"versus {reference}", [_cell(count) for count in counts]))
    by_cell = [
        versus
        and f"better {versus['better']}, same {versus['same']}, worse {versus['worse']}, unscored in "
        f"{versus['unscored']}, p {versus['sign_test_p']:.3g}"
        for versus in (run["versus_reference_by_start_cell"] for run in runs.values())
    ]
    table.append((f"versus {reference} by start cell", [_cell(count) for count in by_cell]))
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
    two runs, a label given twice, one directory under two labels, an --output_path or --dashboard_path that exists or
    whose directory does not, the two naming one file, or a run ``read_run`` or runs ``reject_incomparable_runs``
    refuses."""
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
    parser.add_argument(
        "--dashboard_path",
        type=Path,
        help="A new file to write the comparison to as an HTML page as well, with each row's episodes side by side.",
    )
    parser.add_argument(
        "--allow_different_commits",
        action="store_true",
        help="Accept runs played from other commits, though nothing then compares the environment's code they ran "
        "(default: refuse them).",
    )
    args = parser.parse_args(argv)
    labels = [label for label, _ in args.runs]
    if len(labels) < 2:
        parser.error("one run named: name two or more, the first the reference")
    if repeated := sorted({label for label in labels if labels.count(label) > 1}):
        parser.error(f"label {', '.join(repeated)} names more than one run: give each run a label of its own")
    directories = [directory.resolve() for _, directory in args.runs]
    if shared := [
        label for label, directory in zip(labels, directories, strict=True) if directories.count(directory) > 1
    ]:
        parser.error(f"{', '.join(shared)} name the same run directory: give each label a run of its own")
    for option, path in (("--output_path", args.output_path), ("--dashboard_path", args.dashboard_path)):
        if path is not None and path.exists():
            parser.error(f"{option} {path} already exists: name a new file")
        if path is not None and not path.parent.is_dir():
            parser.error(
                f"{option} {path}: its directory {path.parent} does not exist: name a file in a directory that exists"
            )
    if (
        args.output_path is not None
        and args.dashboard_path is not None
        and args.output_path.resolve() == args.dashboard_path.resolve()
    ):
        parser.error(
            f"--output_path {args.output_path} and --dashboard_path {args.dashboard_path} name the same file: give "
            f"each a file of its own"
        )
    try:
        args.runs = [read_run(label, directory) for label, directory in args.runs]
        reject_incomparable_runs(args.runs, allow_different_commits=args.allow_different_commits)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return args


def main(argv: list[str] | None = None) -> int:
    """0 once the comparison of the runs named is printed and, under --output_path, written there as JSON and, under
    --dashboard_path, there as an HTML page. A file that cannot be built, created or written leaves none of the files
    this call created behind, so that running it again is not refused them, and re-raises."""
    args = parse_args(argv)
    comparison = build_comparison(args.runs)
    print(format_comparison(comparison))
    texts: dict[Path, str] = {}
    if args.output_path is not None:
        texts[args.output_path] = f"{json.dumps(comparison, indent=2)}\n"
    if args.dashboard_path is not None:
        episodes = {run.label: list(zip(run.report["episodes"], run.episodes, strict=True)) for run in args.runs}
        texts[args.dashboard_path] = build_dashboard(comparison, episodes)
    created: list[Path] = []
    try:
        for path, text in texts.items():
            # Created exclusively, so a file written there since the check above is never overwritten or removed.
            with path.open("x", encoding="utf-8") as file:
                created.append(path)
                file.write(text)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
