"""The commands of a Spark recovery eval against a model a vLLM server serves, and the checks of its inputs: the
server's argument list, the eval command each seed runs, the seeds a run takes and where each seed's report and
records land, in an output directory refused inside the repository or over an earlier result."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path, PurePath

REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_SCRIPT = Path(__file__).resolve().with_name("evaluate.py").relative_to(REPO_ROOT).as_posix()
# What follows the image name in a `docker run` of Halo's vLLM image, whose entrypoint is `vllm serve`. It holds no
# key: the server reads one from $VLLM_API_KEY when --api-key is absent. 2048 tokens hold a prompt of up to 1,536
# tokens and the eval's 512-token answer budget.
SERVE_ARGUMENTS = (
    "{model}",
    "--served-model-name",
    "{model}",
    "--dtype",
    "bfloat16",
    "--max-model-len",
    "2048",
    "--gpu-memory-utilization",
    "0.90",
    "--port",
    "{port}",
)


def build_serve_command(model: str, port: int) -> list[str]:
    """``vllm serve`` with :data:`SERVE_ARGUMENTS`, serving ``model`` under its own name on ``port``."""
    return ["vllm", "serve", *(argument.format(model=model, port=port) for argument in SERVE_ARGUMENTS)]


def build_eval_command(
    model: str,
    seed: int,
    table: PurePath,
    split: PurePath,
    base_url: str,
    output_path: PurePath,
    items: int | None = None,
    draw: int | None = None,
) -> list[str]:
    """The eval command of seed ``seed`` against ``base_url``, run from the repository root. It carries no key: the
    command reads the endpoint's from $VLLM_API_KEY. An omitted ``items`` or ``draw`` keeps the command's default."""
    command = ["python", EVAL_SCRIPT, "--model", model, "--seed", str(seed), "--table", str(table)]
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


def reject_output_dir(output_dir: Path, seeds: Sequence[int]) -> None:
    """Raises ValueError when ``output_dir`` lies inside the repository, where a result could be committed with the
    code, or already holds a report or records of one of ``seeds``."""
    if output_dir.resolve().is_relative_to(REPO_ROOT):
        raise ValueError(f"--output_dir {output_dir} lies inside the repository {REPO_ROOT}: name one outside it")
    if taken := [path.name for seed in seeds for path in seed_output_paths(output_dir, seed) if path.exists()]:
        raise ValueError(f"--output_dir {output_dir} already holds {', '.join(taken)}: name a new directory")
