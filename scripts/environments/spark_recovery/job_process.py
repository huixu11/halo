"""The contract between the recorder and the process that runs one Spark job: the command that starts it, the files
it leaves in its output directory, and the JobResult it saves there, whose output digest ignores row order."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal, get_args

from scripts.environments.spark_recovery.replay_table import Scenario
from scripts.environments.spark_recovery.scenarios import JOB_DESCRIPTIONS

JOB_SCRIPT = Path(__file__).with_name("spark_jobs.py")
RESULT_FILE = "result.json"
EVENT_LOG_DIR = "events"
SPARK_LOCAL_DIR = "local"

JobStatus = Literal["success", "failed"]


@dataclass(frozen=True)
class JobResult:
    """What one job process reports: its ``status``, the seconds its Spark action took, the digest of a success's
    collected rows, the class and text of the exception a failure raised, and the path of its event log relative to
    its output directory (None when Spark wrote none)."""

    status: JobStatus
    elapsed_s: float
    digest: str | None
    exception_class: str | None
    exception_text: str | None
    event_log: str | None

    def __post_init__(self) -> None:
        if self.status not in get_args(JobStatus):
            raise ValueError(f"status {self.status!r} is not one of {get_args(JobStatus)}")
        if not (isinstance(self.elapsed_s, int | float) and math.isfinite(self.elapsed_s) and self.elapsed_s >= 0):
            raise ValueError(f"elapsed_s {self.elapsed_s!r} is not a finite, non-negative number of seconds")
        succeeded = self.status == "success"
        if (
            succeeded != (self.digest is not None)
            or succeeded != (self.exception_class is None)
            or (self.exception_class is None) != (self.exception_text is None)
        ):
            raise ValueError("a success carries a digest and no exception, a failure an exception class and text")


@dataclass(frozen=True)
class JobArguments:
    """What a job process runs: template ``job`` with ``parameters`` under ``configuration``, writing into
    ``output_dir``."""

    job: str
    parameters: dict[str, object]
    configuration: dict[str, object]
    output_dir: Path


def build_job_command(scenario: Scenario, configuration: Mapping[str, str], output_dir: Path) -> list[str]:
    """The command running ``scenario``'s job under ``configuration`` in a fresh interpreter, writing into
    ``output_dir``."""
    return [
        sys.executable,
        str(JOB_SCRIPT),
        "--job",
        scenario.job,
        "--parameters",
        json.dumps(dict(scenario.parameters)),
        "--configuration",
        json.dumps(dict(configuration)),
        "--output_dir",
        str(output_dir),
    ]


def _json_object(text: str) -> dict[str, object]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"{text!r} is no JSON: {error}") from error
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError(f"{text!r} is no JSON object")
    return value


def parse_job_arguments(argv: Sequence[str] | None = None) -> JobArguments:
    """The arguments of a :func:`build_job_command` command line, without its interpreter and script."""
    parser = argparse.ArgumentParser(description="Runs one Spark job and saves its JobResult.")
    parser.add_argument("--job", required=True, choices=sorted(JOB_DESCRIPTIONS), help="The job template.")
    parser.add_argument("--parameters", required=True, type=_json_object, help="The scenario's parameters as JSON.")
    parser.add_argument("--configuration", required=True, type=_json_object, help="The configuration as JSON.")
    parser.add_argument("--output_dir", required=True, type=Path, help="Directory the result and the event log go to.")
    options = parser.parse_args(argv)
    return JobArguments(options.job, options.parameters, options.configuration, options.output_dir)


def output_digest(rows: Iterable[Sequence[object]]) -> str:
    """The digest of a job's collected rows: their count, then the sum modulo 2**128 of the first 16 bytes of each
    row's sha256, a row hashed as the repr of its values as a tuple. It ignores the order the executors delivered
    the rows in and nothing else."""
    count, total = 0, 0
    for row in rows:
        count += 1
        total += int.from_bytes(hashlib.sha256(repr(tuple(row)).encode()).digest()[:16], "big")
    return f"{count}:{total % 2**128:032x}"


def save_job_result(result: JobResult, output_dir: Path) -> None:
    """Write ``result`` to ``output_dir`` as :data:`RESULT_FILE`."""
    (output_dir / RESULT_FILE).write_text(json.dumps(asdict(result)) + "\n", encoding="utf-8")


def find_job_result(output_dir: Path) -> JobResult | None:
    """The JobResult saved in ``output_dir``; None when its process saved none."""
    path = output_dir / RESULT_FILE
    if not path.is_file():
        return None
    entry = json.loads(path.read_text(encoding="utf-8"))
    names = {field.name for field in fields(JobResult)}
    if not isinstance(entry, dict) or set(entry) != names:
        raise ValueError(f"{path} holds no JobResult, a JSON object holding exactly {sorted(names)}")
    return JobResult(**entry)


def find_event_log(output_dir: Path) -> Path | None:
    """The event log Spark wrote under ``output_dir``, finished or still in progress; None when it wrote none.
    Raises when there are several, since one job process runs one application."""
    directory = output_dir / EVENT_LOG_DIR
    logs = sorted(path for path in directory.iterdir() if path.is_file()) if directory.is_dir() else []
    if len(logs) > 1:
        raise ValueError(f"{directory} holds {len(logs)} event logs, where one job process writes one")
    return logs[0] if logs else None
