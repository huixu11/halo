#!/usr/bin/env python
"""Prints the SparkPilot report card of eval runs: ``python scripts/environments/sparkpilot_eval/evaluate.py
--trajectories <name>=<trajectories.jsonl> [<name>=<file> ...] [--reference_policies] [--dataset <rows.jsonl>]
[--replay_seed <n>] [--output_path <file>]``. A trajectory file is what ``eval_env.py --env_type sparkpilot
--save_trajectories`` writes; ``--reference_policies`` adds the model-free floor and ceiling on ``--dataset``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/environments/sparkpilot_eval/evaluate.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.environments.tasks.sparkpilot_service.client import (  # noqa: E402
    EVAL_PATH,
    PLANS_PATH,
    REPLAY_PATHS,
    SKEW_PATH,
    ReplayTable,
)
from halo.log import configure_cli_logging  # noqa: E402
from scripts.environments.sparkpilot_eval.episode_outcomes import read_episodes, replay_episodes  # noqa: E402
from scripts.environments.sparkpilot_eval.metrics import format_report, report_card  # noqa: E402
from scripts.environments.sparkpilot_eval.reference_policies import (  # noqa: E402
    REFERENCE_POLICIES,
    play_reference_policy,
)


def _named_path(value: str) -> tuple[str, str]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError(f"expected <name>=<trajectories.jsonl>, got {value!r}")
    return name, path


def main(argv: Sequence[str] | None = None) -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectories", nargs="*", type=_named_path, default=[], help="Eval runs to score, each <name>=<file>."
    )
    parser.add_argument(
        "--reference_policies", action="store_true", help="Also score the model-free policies on --dataset."
    )
    parser.add_argument(
        "--dataset", default=EVAL_PATH, help="Rows the reference policies play (default: %(default)s)."
    )
    parser.add_argument(
        "--replay_seed", type=int, default=0, help="The eval runs' replay_seed (default: %(default)s)."
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed of the bootstrap intervals (default: %(default)s).")
    parser.add_argument("--output_path", default=None, help="Optional JSON file for the cards and every episode.")
    args = parser.parse_args(argv)
    if not args.trajectories and not args.reference_policies:
        parser.error("nothing to score: pass --trajectories or --reference_policies")

    table = ReplayTable.from_files(REPLAY_PATHS, PLANS_PATH, SKEW_PATH)
    outcomes, left_out = {}, {}
    if args.reference_policies:
        with open(args.dataset) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for name, policy in REFERENCE_POLICIES.items():
            outcomes[name] = play_reference_policy(policy, rows, table, replay_seed=args.replay_seed)
    for name, path in args.trajectories:
        outcomes[name], left_out[name] = replay_episodes(read_episodes(path), table, replay_seed=args.replay_seed)

    cards = {name: report_card(episodes, seed=args.seed) for name, episodes in outcomes.items()}
    print(format_report(cards))
    for name, counts in left_out.items():
        if any(counts.values()):
            print(f"\n{name}: left out {counts['generation_errors']} generation errors, {counts['invalid']} invalid")
    if args.output_path:
        dump = {
            "cards": cards,
            "left_out": left_out,
            "episodes": {name: [dataclasses.asdict(e) for e in episodes] for name, episodes in outcomes.items()},
        }
        Path(args.output_path).write_text(json.dumps(dump, indent=2) + "\n")


if __name__ == "__main__":
    main()
