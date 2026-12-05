"""Checks a served model's general ability on a seeded draw of knowledge (MMLU), math (GSM8K) and tool-use (BFCL)
questions, asked with greedy decoding through an OpenAI-compatible endpoint, by default ``$VLLM_SERVER_URL/v1`` when
that is set; tool use needs a server started with ``--enable-auto-tool-choice --tool-call-parser hermes``. Usage:
``python scripts/environments/spark_recovery/evaluate_general_ability.py --model <served name> --seed <n> [--questions
<n>] [--base_url <url>] [--output_path <file>] [--max_workers <n>]`` prints one JSON line."""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from openai import AsyncOpenAI

REPO_ROOT = Path(__file__).resolve().parents[3]
# `python scripts/environments/spark_recovery/evaluate_general_ability.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.env import env_str  # noqa: E402
from halo.inference.openai_client import build_openai_client, generate_openai_response  # noqa: E402
from halo.log import configure_cli_logging  # noqa: E402
from scripts.cli_arguments import add_openai_endpoint_args  # noqa: E402
from scripts.environments.spark_recovery.evaluation import (  # noqa: E402
    MAX_ANSWER_TOKENS,
    MAX_CONCURRENT_REQUESTS,
    TEMPERATURE,
    ask_concurrently,
    save_records,
)
from scripts.environments.spark_recovery.general_ability import (  # noqa: E402
    BFCL_DATASET,
    BFCL_FILES,
    BFCL_REVISION,
    GSM8K_CONFIG,
    GSM8K_DATASET,
    GSM8K_REVISION,
    MMLU_CONFIG,
    MMLU_DATASET,
    MMLU_REVISION,
    TEST_SPLIT,
    Question,
    Reply,
    Task,
    build_knowledge_pool,
    build_math_pool,
    build_report,
    build_tool_use_pool,
    draw_questions,
    grade_replies,
)


def _bfcl_rows(name: str) -> list[dict]:
    """The JSON object on each line of BFCL's file ``name``, at the pinned revision."""
    path = hf_hub_download(BFCL_DATASET, name, repo_type="dataset", revision=BFCL_REVISION)
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def _build_pools() -> dict[Task, list[Question]]:
    """Each task's pool, read from its dataset at the pinned revision."""
    mmlu = load_dataset(MMLU_DATASET, MMLU_CONFIG, split=TEST_SPLIT, revision=MMLU_REVISION)
    gsm8k = load_dataset(GSM8K_DATASET, GSM8K_CONFIG, split=TEST_SPLIT, revision=GSM8K_REVISION)
    return {
        "knowledge": build_knowledge_pool(mmlu),
        "math": build_math_pool(gsm8k),
        "tool_use": build_tool_use_pool(
            [row for questions, _ in BFCL_FILES for row in _bfcl_rows(questions)],
            [row for _, answers in BFCL_FILES for row in _bfcl_rows(answers)],
        ),
    }


async def _reply(question: Question, *, client: AsyncOpenAI, model: str) -> Reply:
    """``model``'s reply to ``question`` under the eval's sampling settings, with the tool calls the server parsed."""
    response = await generate_openai_response(
        model,
        question.messages,
        client=client,
        temperature=TEMPERATURE,
        max_tokens=MAX_ANSWER_TOKENS,
        tools=question.tools or None,
    )
    calls = tuple((call.function.name, call.function.arguments) for call in response.tool_calls or ())
    return Reply(response.answer or "", calls)


def main(argv: Sequence[str] | None = None) -> None:
    configure_cli_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    add_openai_endpoint_args(parser, model_help="Served name of the model to check.")
    if server_url := env_str("VLLM_SERVER_URL"):
        parser.set_defaults(base_url=f"{server_url.rstrip('/')}/v1")
    parser.add_argument("--seed", type=int, required=True, help="Seed of the draw from each task's pool.")
    parser.add_argument(
        "--questions", type=int, help="Questions per task at most, for a smoke run (default: each task's full draw)."
    )
    parser.add_argument("--output_path", type=Path, help="A new JSONL file to write the per-question records to.")
    parser.add_argument(
        "--max_workers",
        type=int,
        default=MAX_CONCURRENT_REQUESTS,
        help="Requests in flight at once (default: %(default)s).",
    )
    options = parser.parse_args(argv)
    if options.output_path is not None and options.output_path.exists():
        parser.error(f"--output_path {options.output_path} exists: name a new file")
    questions = draw_questions(_build_pools(), options.seed, options.questions)
    client = build_openai_client(base_url=options.base_url, api_key_override=options.api_key)
    reply = functools.partial(_reply, client=client, model=options.model)
    records = grade_replies(questions, asyncio.run(ask_concurrently(questions, reply, options.max_workers)))
    if options.output_path is not None:
        save_records(records, options.output_path)
    print(json.dumps(build_report(options.model, options.seed, records)))


if __name__ == "__main__":
    main()
