"""The commands of a Spark recovery eval against a model a vLLM server serves, and the checks of its inputs: the
server's argument list, the eval command each seed runs, the seeds a run takes and where each seed's report and
records land."""

from __future__ import annotations

from pathlib import Path, PurePath

from scripts.environments.spark_recovery.repository import REPO_ROOT

EVAL_SCRIPT = Path(__file__).resolve().with_name("evaluate.py").relative_to(REPO_ROOT).as_posix()
# What follows the image name in a `docker run` of Halo's vLLM image, whose entrypoint is `vllm serve`: the model, a
# Hub id or a checkpoint directory, and the name the eval asks for it by. It holds no key: the server reads one from
# $VLLM_API_KEY when --api-key is absent. 2048 tokens hold a prompt of up to 1,536 tokens and the eval's 512-token
# answer budget.
SERVE_ARGUMENTS = (
    "{model}",
    "--served-model-name",
    "{served_name}",
    "--dtype",
    "bfloat16",
    "--max-model-len",
    "2048",
    "--gpu-memory-utilization",
    "0.90",
    "--port",
    "{port}",
)


def build_serve_command(model: str, served_name: str, port: int) -> list[str]:
    """``vllm serve`` with :data:`SERVE_ARGUMENTS`, serving ``model`` under ``served_name`` on ``port``."""
    return [
        "vllm",
        "serve",
        *(argument.format(model=model, served_name=served_name, port=port) for argument in SERVE_ARGUMENTS),
    ]


def build_eval_command(
    model: str,
    seed: int,
    table: PurePath | None,
    split: PurePath,
    base_url: str,
    output_path: PurePath,
    items: int | None = None,
    draw: int | None = None,
) -> list[str]:
    """The eval command of seed ``seed`` against ``base_url``, run from the repository root, on the replay table in
    ``table``, or the published one the command downloads when None. It carries no key: the command reads the
    endpoint's from $VLLM_API_KEY. An omitted ``items`` or ``draw`` keeps the command's default."""
    command = ["python", EVAL_SCRIPT, "--model", model, "--seed", str(seed)]
    if table is not None:
        command += ["--table", str(table)]
    command += ["--split", str(split), "--base_url", base_url, "--output_path", str(output_path)]
    if items is not None:
        command += ["--items", str(items)]
    if draw is not None:
        command += ["--draw", str(draw)]
    return command


def parse_seeds(text: str) -> tuple[int, ...]:
    """The seeds of a comma-separated list such as ``0,1,2``, in order. Raises ValueError on anything but distinct
    non-negative integers."""
    try:
        seeds = tuple(int(part) for part in text.split(","))
    except ValueError:
        raise ValueError(f"--seeds takes comma-separated integers such as 0,1,2, not {text!r}") from None
    if min(seeds) < 0 or len(set(seeds)) < len(seeds):
        raise ValueError(f"--seeds takes distinct non-negative integers, not {text!r}")
    return seeds


def seed_output_paths(output_dir: Path, seed: int) -> tuple[Path, Path]:
    """Where seed ``seed``'s JSON report and per-item records land in ``output_dir``."""
    return output_dir / f"report-seed{seed}.json", output_dir / f"records-seed{seed}.jsonl"
