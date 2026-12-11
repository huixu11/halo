"""Builds a SparkPilot split that holds out whole jobs, faults or memory budgets: every training row that matches a
``--hold`` rule moves to the eval rows, which keep the rows they already hold.

  python scripts/environments/sparkpilot_splits/holdout_split.py --hold job=broadcast_join --out_dir <folder>
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from halo.environments.tasks.sparkpilot_service.client import EVAL_PATH, TRAIN_PATH

HOLD_FIELDS = ("job", "fault", "memory_budget")
TRAIN_NAME = os.path.basename(TRAIN_PATH)
EVAL_NAME = os.path.basename(EVAL_PATH)


def parse_rule(text: str) -> tuple[str, str]:
    """``field=value`` with a field of :data:`HOLD_FIELDS`, as (field, value). Raises on any other text."""
    field, sep, value = text.partition("=")
    if not sep or field not in HOLD_FIELDS or not value:
        raise ValueError(f"a hold rule is <field>=<value> with a field of {HOLD_FIELDS}, not {text!r}")
    return field, value


def read_rows(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def hold_out(
    train: Sequence[Mapping[str, Any]], held_eval: Sequence[Mapping[str, Any]], rules: Iterable[tuple[str, str]]
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """(train rows, eval rows): the training rows that match any rule follow the eval rows. Raises on a rule no row
    matches, and on a training row whose job id is also an eval row's."""
    rules = list(rules)
    for field, value in rules:
        if not any(row[field] == value for row in (*train, *held_eval)):
            raise ValueError(f"no row has {field} = {value!r}")
    eval_ids = {row["spark_job_id"] for row in held_eval}
    if any(row["spark_job_id"] in eval_ids for row in train):
        raise ValueError("a spark_job_id is in both the training and the eval rows")

    def held(row: Mapping[str, Any]) -> bool:
        return any(row[field] == value for field, value in rules)

    return [row for row in train if not held(row)], [*held_eval, *(row for row in train if held(row))]


def write_rows(path: str, rows: Iterable[Mapping[str, Any]]) -> None:
    # LF on every host, so a split's file hashes alike wherever it was written.
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--hold", nargs="+", required=True, help=f"Rules <field>=<value>, field one of {', '.join(HOLD_FIELDS)}."
    )
    parser.add_argument("--train", default=TRAIN_PATH, help="Training rows (default: the packaged ones).")
    parser.add_argument("--eval", default=EVAL_PATH, help="Eval rows (default: the packaged ones).")
    parser.add_argument("--out_dir", required=True, help=f"A new folder for {TRAIN_NAME} and {EVAL_NAME}.")
    args = parser.parse_args(argv)
    train, held_eval = hold_out(read_rows(args.train), read_rows(args.eval), map(parse_rule, args.hold))
    os.makedirs(args.out_dir, exist_ok=False)
    write_rows(os.path.join(args.out_dir, TRAIN_NAME), train)
    write_rows(os.path.join(args.out_dir, EVAL_NAME), held_eval)
    print(json.dumps({"train_rows": len(train), "eval_rows": len(held_eval), "hold": args.hold}))


if __name__ == "__main__":
    main()
