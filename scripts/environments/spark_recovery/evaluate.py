"""Evaluates a served model on one draw of the held-out items of a Spark recovery split: asks each through an
OpenAI-compatible endpoint and scores the answers against the replay table. Usage: ``python
scripts/environments/spark_recovery/evaluate.py --model <served name> --seed <n> [--table <dir>] --split <file>
[--items <n>] [--draw <n>] [--base_url <url>] [--output_path <file>] [--max_workers <n>]`` prints one JSON line;
``--base_url`` defaults to ``$VLLM_SERVER_URL/v1`` when that is set."""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from openai import AsyncOpenAI

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/environments/spark_recovery/evaluate.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.env import env_str  # noqa: E402
from halo.inference.openai_client import build_openai_client, generate_openai_response  # noqa: E402
from halo.log import configure_cli_logging  # noqa: E402
from scripts.cli_arguments import add_openai_endpoint_args  # noqa: E402
from scripts.environments.spark_recovery.evaluation import (  # noqa: E402
    ITEMS_PER_DRAW,
    MAX_ANSWER_TOKENS,
    MAX_CONCURRENT_REQUESTS,
    REPORTED_DRAW,
    TEMPERATURE,
    Messages,
    answer_items,
    build_report,
    heldout_draw,
    save_records,
    score_answers,
)
from scripts.environments.spark_recovery.published_table import TABLE_HELP, resolve_table_dir  # noqa: E402
from scripts.environments.spark_recovery.replay_table import load_replay_table  # noqa: E402
from scripts.environments.spark_recovery.scenario_split import load_scenario_split  # noqa: E402


async def _reply_text(messages: Messages, *, client: AsyncOpenAI, model: str) -> str | None:
    """The text of ``model``'s reply to ``messages`` under the eval's sampling settings."""
    response = await generate_openai_response(
        model, messages, client=client, temperature=TEMPERATURE, max_tokens=MAX_ANSWER_TOKENS
    )
    return response.answer


def main(argv: Sequence[str] | None = None) -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    add_openai_endpoint_args(parser, model_help="Served name of the model to evaluate.")
    if server_url := env_str("VLLM_SERVER_URL"):
        parser.set_defaults(base_url=f"{server_url.rstrip('/')}/v1")
    parser.add_argument("--seed", type=int, required=True, help="Seed of the shown and the replayed runs.")
    parser.add_argument("--table", type=Path, help=TABLE_HELP)
    parser.add_argument("--split", type=Path, required=True, help="The scenario split's JSON file.")
    parser.add_argument("--items", type=int, default=ITEMS_PER_DRAW, help="Items per draw (default: %(default)s).")
    parser.add_argument(
        "--draw",
        type=int,
        default=REPORTED_DRAW,
        help="Draw of the held-out pool to evaluate on: the default is the reported eval set, any other draw a fresh "
        "one (default: %(default)s).",
    )
    parser.add_argument("--output_path", type=Path, help="A new JSONL file to write the per-item records to.")
    parser.add_argument(
        "--max_workers",
        type=int,
        default=MAX_CONCURRENT_REQUESTS,
        help="Requests in flight at once (default: %(default)s).",
    )
    options = parser.parse_args(argv)
    if options.output_path is not None and options.output_path.exists():
        parser.error(f"--output_path {options.output_path} exists: name a new file")
    table = load_replay_table(resolve_table_dir(options.table))
    items = heldout_draw(table, load_scenario_split(options.split, table), options.items, options.draw)
    client = build_openai_client(base_url=options.base_url, api_key_override=options.api_key)
    reply = functools.partial(_reply_text, client=client, model=options.model)
    answers = asyncio.run(answer_items(table, items, options.seed, reply, options.max_workers))
    evaluation = score_answers(table, items, answers, options.seed)
    if options.output_path is not None:
        save_records(evaluation.records, options.output_path)
    print(json.dumps(build_report(options.model, options.seed, options.draw, evaluation)))


if __name__ == "__main__":
    main()
