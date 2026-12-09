"""How far SparkPilot eval rows repeat the training rows: the prompt, the first observation (``get_summary`` of the
start run) as it reads and with its numbers masked, the start config's distance to the nearest training start, and
whether training rows lead to the same best fix within the memory budget. Overall, per job, fault and memory budget.

  python scripts/environments/sparkpilot_splits/overlap.py [--train <rows>] [--eval <rows>] [--output_path <file>]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from halo.environments.tasks.sparkpilot_service.client import (
    CONFIG_OPTIONS,
    EVAL_PATH,
    MEMORY_KEY,
    PLANS_PATH,
    REPLAY_PATHS,
    SKEW_PATH,
    TRAIN_PATH,
    ReplaySparkToolsClient,
    ReplayTable,
    parse_job_id,
)
from scripts.environments.sparkpilot_splits.holdout_split import read_rows

NGRAM = 8
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def first_observations(table: ReplayTable, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The ``get_summary`` text each row's episode opens on, in row order."""
    client = ReplaySparkToolsClient(table)

    async def read_all() -> list[str]:
        try:
            return [
                await client.get_summary(job_id=row["spark_job_id"], session_id=str(position))
                for position, row in enumerate(rows)
            ]
        finally:
            await client.aclose()

    return asyncio.run(read_all())


def mask_numbers(text: str) -> str:
    """``text`` with every number replaced by ``#``: run times, sizes and counts no longer tell two texts apart."""
    return NUMBER.sub("#", text)


def word_ngrams(text: str, n: int = NGRAM) -> frozenset[tuple[str, ...]]:
    """The word ``n``-grams of ``text``; at ``NGRAM`` words a shared n-gram is a shared phrase."""
    words = text.split()
    return frozenset(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def nearest_similarity(item: frozenset, pool: Sequence[frozenset]) -> float:
    """The largest Jaccard similarity of ``item`` to a member of ``pool``, 0 for an empty pool or item."""
    return max((len(item & other) / len(item | other) for other in pool if item or other), default=0.0)


def config_distance(a: Mapping[str, str], b: Mapping[str, str]) -> int:
    """How many config keys differ."""
    return sum(a[key] != b[key] for key in a)


def _memory_rank(memory: str) -> int:
    return CONFIG_OPTIONS[MEMORY_KEY][2].index(memory)


def resolve_budget(row: Mapping[str, Any]) -> str:
    """The executor-memory budget of ``row``'s start, the largest memory on the grid when its job id names none."""
    return parse_job_id(row["spark_job_id"])[1] or CONFIG_OPTIONS[MEMORY_KEY][2][-1]


def find_best_fix(table: ReplayTable, job: str, budget: str) -> tuple[str, str] | None:
    """The (rewrite, cell id) whose median correct time is ``job``'s best within ``budget`` in the table's
    ``best_within_budget``, among cells correct in most runs; ``None`` where no code and config within it fixes the
    job. Raises when no cell holds that time."""
    best = table.best_within_budget[(job, budget)]
    if best is None:
        return None
    for (cell_job, rewrite, cell), records in table.by_cell.items():
        correct = [
            record["job_wall_s"]
            for record in records
            if record["status"] == "success" and record["output_checksum"] == table.reference_checksum[job]
        ]
        if (
            cell_job == job
            and _memory_rank(records[0]["config"][MEMORY_KEY]) <= _memory_rank(budget)
            and len(correct) * 2 > len(records)
            and statistics.median(correct) == best
        ):
            return rewrite, cell
    raise RuntimeError(f"no cell of {job!r} within {budget} has the best time {best} the replay table records")


def _start(table: ReplayTable, row: Mapping[str, Any]) -> Mapping[str, Any]:
    return table.by_record[parse_job_id(row["spark_job_id"])[0]]


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "p10": round(ordered[int(0.1 * (len(ordered) - 1))], 3),
        "median": round(statistics.median(ordered), 3),
        "p90": round(ordered[int(0.9 * (len(ordered) - 1))], 3),
        "max": round(ordered[-1], 3),
    }


def _group_report(measures: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(measures)
    return {
        "rows": n,
        "prompt_in_training": round(sum(m["prompt_in_training"] for m in measures) / n, 3),
        "observation_in_training": round(sum(m["observation_in_training"] for m in measures) / n, 3),
        "observation_in_training_but_numbers": round(sum(m["masked_in_training"] for m in measures) / n, 3),
        "nearest_observation_similarity": _quantiles([m["similarity"] for m in measures]),
        "nearest_observation_similarity_numbers_masked": _quantiles([m["masked_similarity"] for m in measures]),
        "start_config_distance": {
            str(distance): count
            for distance, count in sorted(
                Counter(m["config_distance"] for m in measures).items(), key=lambda item: str(item[0])
            )
        },
        "best_fix_in_training": round(sum(m["best_fix_in_training"] for m in measures) / n, 3),
    }


def overlap_report(
    table: ReplayTable, train: Sequence[Mapping[str, Any]], held_eval: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Each measure's share over the eval rows, overall and per job, fault and memory budget. A job has one prompt,
    so ``prompt_in_training`` says whether training holds that job. A row's best fix is ``find_best_fix`` of its job
    and budget, ``None`` (escalate) included. Similarity is the word ``NGRAM``-gram Jaccard of an eval row's first
    observation to the nearest training row's, over every job; the start config distance is to the nearest training
    start of the same job (every job shares the grid), ``None`` when training has no row of that job."""
    train_text = first_observations(table, train)
    eval_text = first_observations(table, held_eval)
    train_texts = set(train_text)
    train_masked_texts = {mask_numbers(text) for text in train_text}
    train_grams = [word_ngrams(text) for text in train_text]
    train_masked = [word_ngrams(mask_numbers(text)) for text in train_text]
    train_prompts = {row["prompt"] for row in train}
    train_starts: dict[str, list[Mapping[str, str]]] = {}
    for row in train:
        train_starts.setdefault(row["job"], []).append(_start(table, row)["config"])
    fixes = {
        (row["job"], resolve_budget(row)): find_best_fix(table, row["job"], resolve_budget(row))
        for row in (*train, *held_eval)
    }
    train_fixes = {(row["job"], fixes[(row["job"], resolve_budget(row))]) for row in train}
    measures = []
    for row, text in zip(held_eval, eval_text, strict=True):
        start = _start(table, row)["config"]
        measures.append(
            {
                "job": row["job"],
                "fault": row["fault"],
                "memory_budget": resolve_budget(row),
                "prompt_in_training": row["prompt"] in train_prompts,
                "observation_in_training": text in train_texts,
                "masked_in_training": mask_numbers(text) in train_masked_texts,
                "similarity": nearest_similarity(word_ngrams(text), train_grams),
                "masked_similarity": nearest_similarity(word_ngrams(mask_numbers(text)), train_masked),
                "config_distance": min(
                    (config_distance(start, other) for other in train_starts.get(row["job"], ())), default=None
                ),
                "best_fix_in_training": (row["job"], fixes[(row["job"], resolve_budget(row))]) in train_fixes,
            }
        )
    groups: dict[str, list[Mapping[str, Any]]] = {"all": measures}
    for key in ("job", "fault", "memory_budget"):
        for m in measures:
            groups.setdefault(f"{key}:{m[key]}", []).append(m)
    return {
        "train_rows": len(train),
        "eval_rows": len(held_eval),
        "ngram": NGRAM,
        "groups": {name: _group_report(group) for name, group in groups.items()},
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", default=TRAIN_PATH, help="Training rows (default: the packaged ones).")
    parser.add_argument("--eval", default=EVAL_PATH, help="Eval rows (default: the packaged ones).")
    parser.add_argument("--output_path", help="Also write the report to this JSON file.")
    args = parser.parse_args(argv)
    table = ReplayTable.from_files(REPLAY_PATHS, PLANS_PATH, SKEW_PATH)
    report = overlap_report(table, read_rows(args.train), read_rows(args.eval))
    text = json.dumps(report, indent=2)
    if args.output_path:
        with open(args.output_path, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
