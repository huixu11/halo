"""Records a replay table by running Spark: plans the cells of scenarios x configurations x repeats, runs each cell's
job in a fresh process under the time limit, appends each raw run to its output directory as the run ends so an
interrupted recording resumes, and assembles and saves the table once every planned cell has its run. Usage:
``python scripts/environments/spark_recovery/recorder.py --output-dir <dir> [--action-space <json file>]
[--scenarios <id,id>] [--repeats <n>] [--workers <n>]``; modal_recorder records the same plans on Modal."""

from __future__ import annotations

import argparse
import contextlib
import functools
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Literal, get_args

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/environments/spark_recovery/recorder.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.environments.spark_recovery.action_space import (  # noqa: E402
    ActionSpace,
    build_action_space,
    configuration_key,
)
from scripts.environments.spark_recovery.error_text import summarize_error  # noqa: E402
from scripts.environments.spark_recovery.event_log import parse_event_log  # noqa: E402
from scripts.environments.spark_recovery.job_process import (  # noqa: E402
    JobStatus,
    build_job_command,
    find_event_log,
    find_job_result,
)
from scripts.environments.spark_recovery.replay_table import (  # noqa: E402
    ReplayTable,
    RunRecord,
    Scenario,
    save_replay_table,
)
from scripts.environments.spark_recovery.run_environment import (  # noqa: E402
    FIXED_ENVIRONMENT,
    PROCESS_ENVIRONMENT,
    TIME_LIMIT_S,
)
from scripts.environments.spark_recovery.scenarios import build_scenarios  # noqa: E402

RAW_RUNS_FILE = "raw_runs.jsonl"
EVENT_LOGS_DIR = "event_logs"
TABLE_DIR = "table"
JOB_LOG_FILE = "job.log"
LOG_TAIL_LINES = 40

RawStatus = Literal[JobStatus, "timeout"]


@dataclass(frozen=True)
class Cell:
    """One run to record: repeat ``repeat`` of scenario ``scenario_id`` under ``configuration``."""

    scenario_id: str
    configuration: Mapping[str, str]
    repeat: int

    @property
    def key(self) -> tuple[str, str, int]:
        """The cell's identity, whatever the order of its configuration's parameters."""
        return self.scenario_id, configuration_key(self.configuration), self.repeat

    @property
    def stem(self) -> str:
        """A file name stem no other cell shares."""
        digest = hashlib.sha256(configuration_key(self.configuration).encode()).hexdigest()[:12]
        return f"{self.scenario_id}-{digest}-r{self.repeat}"


@dataclass(frozen=True)
class Plan:
    """What one recording covers: every configuration of ``space`` for each of ``scenarios``, ``repeats`` times."""

    space: ActionSpace
    scenarios: tuple[Scenario, ...]
    repeats: int

    def __post_init__(self) -> None:
        if not self.scenarios or self.repeats < 1:
            raise ValueError(f"a plan records at least one scenario once, not {len(self.scenarios)} x {self.repeats}")

    def cells(self) -> list[Cell]:
        """Every cell, repeat by repeat, so an interrupted recording holds whole repeats first."""
        return [
            Cell(scenario.scenario_id, configuration, repeat)
            for repeat in range(self.repeats)
            for scenario in self.scenarios
            for configuration in self.space.configurations()
        ]

    def require_scenario(self, scenario_id: str) -> Scenario:
        """The plan's scenario ``scenario_id``; raises KeyError when it has none."""
        for scenario in self.scenarios:
            if scenario.scenario_id == scenario_id:
                return scenario
        raise KeyError(f"the plan holds no scenario {scenario_id!r}")


@dataclass(frozen=True)
class RawRun:
    """One cell's run as its job process reported it, before assembly judges its output and reads its event log: the
    cell, the job and parameters it ran, its status, the seconds its Spark action took (the time limit for a
    timeout), its digest or exception, its event log's path in the output directory, and the host and fixed
    environment it ran on."""

    scenario_id: str
    configuration: dict[str, str]
    repeat: int
    job: str
    parameters: dict[str, object]
    status: RawStatus
    elapsed_s: float
    digest: str | None
    exception_class: str | None
    exception_text: str | None
    event_log: str | None
    host: dict[str, object]
    environment: dict[str, object]

    def __post_init__(self) -> None:
        if self.status not in get_args(RawStatus):
            raise ValueError(f"status {self.status!r} is not one of {get_args(RawStatus)}")
        carried = {name for name in ("digest", "exception_class", "exception_text") if getattr(self, name) is not None}
        expected = {"success": {"digest"}, "failed": {"exception_class", "exception_text"}, "timeout": set()}
        if carried != expected[self.status]:
            raise ValueError(
                f"a {self.status} run carries {sorted(expected[self.status]) or 'no digest or exception'}, "
                f"not {sorted(carried)}"
            )

    @property
    def cell(self) -> Cell:
        return Cell(self.scenario_id, self.configuration, self.repeat)


@functools.cache
def describe_host() -> dict[str, object]:
    """The interpreter, PySpark and Java a job process runs on, and this machine's platform, CPUs and memory."""
    java = subprocess.run(["java", "-version"], capture_output=True, text=True, check=True)
    return {
        "python": platform.python_version(),
        "pyspark": importlib.metadata.version("pyspark"),
        "java": java.stderr.splitlines()[0],
        "machine": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "memory_mib": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**20,
        },
    }


def _kill_job(process: subprocess.Popen[bytes]) -> None:
    """Kill the job process and, on POSIX, every process of its session: the executor JVM Spark starts there can
    outlive the application."""
    if os.name != "posix":
        process.kill()
        return
    with contextlib.suppress(ProcessLookupError):  # every process of the session has exited
        os.killpg(process.pid, signal.SIGKILL)


def execute_cell(cell: Cell, scenario: Scenario, time_limit_s: float = TIME_LIMIT_S) -> tuple[RawRun, bytes | None]:
    """Run ``cell``'s job in a fresh process and return its raw run and its gzipped event log, None when Spark wrote
    none. A process still running at ``time_limit_s`` is killed with Spark's JVMs and recorded as a timeout; one that
    ends otherwise without saving a result raises with the end of its log."""
    with tempfile.TemporaryDirectory(prefix="spark-recovery-") as work:
        work_dir = Path(work)
        with (work_dir / JOB_LOG_FILE).open("wb") as log:
            process = subprocess.Popen(
                build_job_command(scenario, cell.configuration, work_dir),
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, **PROCESS_ENVIRONMENT},
                start_new_session=True,
            )
            try:
                process.wait(timeout=time_limit_s)
            except subprocess.TimeoutExpired:
                timed_out = True
            else:
                timed_out = False
            finally:
                _kill_job(process)
                process.wait()
        result = None if timed_out else find_job_result(work_dir)
        if not timed_out and (result is None or process.returncode != 0):
            tail = (work_dir / JOB_LOG_FILE).read_text(encoding="utf-8", errors="replace").splitlines()
            raise RuntimeError(
                f"the job process of {cell.stem} exited with code {process.returncode} and "
                f"{'saved no result' if result is None else 'a result'}; the end of its log:\n"
                + "\n".join(tail[-LOG_TAIL_LINES:])
            )
        event_log = find_event_log(work_dir)
        compressed = gzip.compress(event_log.read_bytes()) if event_log is not None else None
    run = RawRun(
        scenario_id=cell.scenario_id,
        configuration=dict(cell.configuration),
        repeat=cell.repeat,
        job=scenario.job,
        parameters=dict(scenario.parameters),
        status="timeout" if result is None else result.status,
        elapsed_s=time_limit_s if result is None else result.elapsed_s,
        digest=None if result is None else result.digest,
        exception_class=None if result is None else result.exception_class,
        exception_text=None if result is None else result.exception_text,
        event_log=None,
        host=describe_host(),
        environment=FIXED_ENVIRONMENT,
    )
    return run, compressed


def record_raw_run(output_dir: Path, run: RawRun, event_log: bytes | None) -> RawRun:
    """Write ``run``'s gzipped event log under :data:`EVENT_LOGS_DIR`, then append the run, pointing at it, to
    :data:`RAW_RUNS_FILE`; returns the run as appended."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if event_log is not None:
        path = output_dir / EVENT_LOGS_DIR / f"{run.cell.stem}.jsonl.gz"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(event_log)
        run = replace(run, event_log=path.relative_to(output_dir).as_posix())
    with (output_dir / RAW_RUNS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(run)) + "\n")
    return run


def read_raw_runs(output_dir: Path) -> list[RawRun]:
    """The raw runs recorded in ``output_dir``, none before the first. Raises naming the line of one that does not
    decode or repeats the cell of an earlier one."""
    path = output_dir / RAW_RUNS_FILE
    if not path.is_file():
        return []
    names = [field.name for field in fields(RawRun)]
    runs: list[RawRun] = []
    lines: dict[tuple[str, str, int], int] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            entry = json.loads(line)
            if not isinstance(entry, dict) or set(entry) != set(names):
                raise ValueError(f"a raw run is a JSON object holding exactly {names}")
            run = RawRun(**entry)
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        first = lines.setdefault(run.cell.key, number)
        if first != number:
            raise ValueError(f"{path}:{number}: a second run of cell {run.cell.stem}, first run at line {first}")
        runs.append(run)
    return runs


def pending_cells(plan: Plan, runs: Iterable[RawRun]) -> list[Cell]:
    """The cells of ``plan`` no run of ``runs`` records yet, in plan order."""
    recorded = {run.cell.key for run in runs}
    return [cell for cell in plan.cells() if cell.key not in recorded]


def record_outcomes(
    output_dir: Path, outcomes: Iterable[tuple[RawRun, bytes | None] | BaseException], total: int
) -> None:
    """Record each outcome of :func:`execute_cell` as it arrives, printing a line per run. An exception in place of an
    outcome leaves its cell pending; raises after the last outcome when any cell raised."""
    errors: list[BaseException] = []
    for number, outcome in enumerate(outcomes, start=1):
        if isinstance(outcome, BaseException):
            errors.append(outcome)
            print(f"{number}/{total} raised: {outcome}", flush=True)
            continue
        run = record_raw_run(output_dir, *outcome)
        print(f"{number}/{total} {run.cell.stem}: {run.status} after {run.elapsed_s:.1f} s", flush=True)
    if errors:
        raise RuntimeError(
            f"{len(errors)} of {total} cells raised and stay pending for the next run of the recorder; the first: "
            f"{errors[0]}"
        ) from errors[0]


def _reference_digest(scenario_id: str, runs: Sequence[RawRun]) -> str | None:
    """The digest most successful runs of the scenario share; None when none succeeded. Raises on a tie."""
    counts = Counter(run.digest for run in runs if run.scenario_id == scenario_id and run.status == "success")
    ranked = counts.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        raise ValueError(
            f"scenario {scenario_id!r}: digests {ranked[0][0]} and {ranked[1][0]} tie with {ranked[0][1]} successful "
            "runs each, so neither is the reference output; record more repeats"
        )
    return ranked[0][0] if ranked else None


def _run_record(run: RawRun, reference: str | None, output_dir: Path) -> RunRecord:
    """The table's record of ``run``: a success off the reference digest is a wrong_output, a failure's exception is
    summarized and the metrics come from its event log."""
    status = "wrong_output" if run.status == "success" and run.digest != reference else run.status
    summary = summarize_error(run.exception_class, run.exception_text) if run.exception_class else None
    metrics = {}
    if run.event_log is not None:
        with gzip.open(output_dir / run.event_log, "rt", encoding="utf-8") as handle:
            metrics = parse_event_log(handle, may_be_truncated=run.status == "timeout")
    return RunRecord(
        run.scenario_id, run.configuration, run.repeat, status, run.elapsed_s, run.exception_class, summary, metrics
    )


def _require_one(values: Iterable[Mapping[str, object]], what: str) -> Mapping[str, object]:
    """The one value every run shares; raises naming ``what`` when they differ."""
    distinct = {json.dumps(value, sort_keys=True): value for value in values}
    if len(distinct) != 1:
        raise ValueError(f"the runs ran on {len(distinct)} different {what}: {sorted(distinct)}")
    return next(iter(distinct.values()))


def assemble_table(plan: Plan, runs: Sequence[RawRun], output_dir: Path) -> ReplayTable:
    """The replay table of ``plan`` from ``runs``, recorded in ``output_dir``; runs of cells off the plan stay out.
    Per scenario, the digest most successful runs share is the reference output and a success with another digest
    is a wrong_output. Raises when a planned cell has no run, a run ran other parameters than its scenario's or on
    another host or environment than the rest, or two digests tie for the reference."""
    by_key = {run.cell.key: run for run in runs}
    cells = plan.cells()
    if missing := [cell for cell in cells if cell.key not in by_key]:
        raise ValueError(
            f"{len(missing)} of the plan's {len(cells)} cells have no run yet, the first {missing[0].stem}: run the "
            "recorder again to record them"
        )
    planned = [by_key[cell.key] for cell in cells]
    for run in planned:
        scenario = plan.require_scenario(run.scenario_id)
        if run.job != scenario.job or run.parameters != dict(scenario.parameters):
            raise ValueError(
                f"run {run.cell.stem} ran {run.job} with {run.parameters}, not scenario {scenario.scenario_id!r}'s "
                f"{scenario.job} with {dict(scenario.parameters)}: record a changed scenario into a new output directory"
            )
    host = _require_one((run.host for run in planned), "hosts")
    environment = _require_one((run.environment for run in planned), "fixed environments")
    references = {
        scenario.scenario_id: _reference_digest(scenario.scenario_id, planned) for scenario in plan.scenarios
    }
    records = [_run_record(run, references[run.scenario_id], output_dir) for run in planned]
    recorder = {**host, "fixed_environment": environment, "repeats": plan.repeats}
    return ReplayTable(plan.space, plan.scenarios, records, recorder)


def save_assembled_table(plan: Plan, output_dir: Path) -> ReplayTable:
    """Assemble ``plan``'s table from the raw runs in ``output_dir``, save it to its :data:`TABLE_DIR` and print each
    scenario's run statuses; returns the table."""
    table = assemble_table(plan, read_raw_runs(output_dir), output_dir)
    save_replay_table(table, output_dir / TABLE_DIR)
    for scenario_id in table.scenarios:
        statuses = Counter(run.status for run in table.runs if run.scenario_id == scenario_id)
        print(f"{scenario_id}: {dict(sorted(statuses.items()))}", flush=True)
    print(f"saved {len(table.runs)} runs to {output_dir / TABLE_DIR}", flush=True)
    return table


def add_plan_arguments(parser: argparse.ArgumentParser) -> None:
    """The options :func:`build_plan` reads, shared by the local and the Modal recorder."""
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="where raw runs, event logs and the table go; a rerun resumes"
    )
    parser.add_argument(
        "--action-space", type=Path, help="a JSON file mapping each parameter to its values; the full grid if omitted"
    )
    parser.add_argument("--with-candidates", action="store_true", help="add the candidate parameters to the full grid")
    parser.add_argument("--scenarios", help="comma-separated scenario ids to record; every scenario if omitted")
    parser.add_argument("--repeats", type=int, default=2, help="runs per (scenario, configuration) cell")


def build_plan(options: argparse.Namespace) -> Plan:
    """The plan :func:`add_plan_arguments`'s options describe; raises on an unknown scenario or on
    ``--with-candidates`` beside ``--action-space``."""
    if options.action_space is None:
        space = build_action_space(options.with_candidates)
    elif options.with_candidates:
        raise ValueError("--with-candidates extends the full grid: list the candidate parameters in --action-space")
    else:
        space = ActionSpace(json.loads(options.action_space.read_text(encoding="utf-8")))
    scenarios = {scenario.scenario_id: scenario for scenario in build_scenarios()}
    wanted = options.scenarios.split(",") if options.scenarios else list(scenarios)
    if unknown := [scenario_id for scenario_id in wanted if scenario_id not in scenarios]:
        raise ValueError(f"no scenario {unknown}: the scenarios are {list(scenarios)}")
    return Plan(space, tuple(scenarios[scenario_id] for scenario_id in wanted), options.repeats)


def parse_plan(parser: argparse.ArgumentParser, argv: Sequence[str] | None) -> tuple[argparse.Namespace, Plan]:
    """``argv``'s options under ``parser``, which carries :func:`add_plan_arguments`'s, and the plan they describe;
    a plan :func:`build_plan` refuses exits through ``parser.error``."""
    options = parser.parse_args(argv)
    try:
        return options, build_plan(options)
    except ValueError as error:
        parser.error(str(error))


def _completed(
    futures: Sequence[Future[tuple[RawRun, bytes | None]]],
) -> Iterator[tuple[RawRun, bytes | None] | BaseException]:
    """Each future's outcome, or the exception it raised, as it completes."""
    for future in as_completed(futures):
        yield future.exception() or future.result()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_arguments(parser)
    parser.add_argument("--workers", type=int, default=1, help="cells run at once, each its own Spark application")
    options, plan = parse_plan(parser, argv)
    pending = pending_cells(plan, read_raw_runs(options.output_dir))
    print(f"{len(pending)} of the plan's {len(plan.cells())} cells to run", flush=True)
    with ThreadPoolExecutor(max_workers=options.workers) as pool:
        futures = [pool.submit(execute_cell, cell, plan.require_scenario(cell.scenario_id)) for cell in pending]
        record_outcomes(options.output_dir, _completed(futures), len(pending))
    save_assembled_table(plan, options.output_dir)


if __name__ == "__main__":
    main()
