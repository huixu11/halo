"""The Spark recovery eval apart from any model client: the held-out pool of a scenario split cut into disjoint draws of
items (:data:`REPORTED_DRAW` the reported eval set, any other draw a fresh one), the answers a model gives a draw's
items, asked with bounded concurrency, and those answers scored into per-item records and summaries overall and per job
template."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scripts.environments.spark_recovery.items import Item, build_items
from scripts.environments.spark_recovery.prompts import build_messages, shown_run
from scripts.environments.spark_recovery.replay_table import ReplayTable, draw_number
from scripts.environments.spark_recovery.scenario_split import ScenarioSplit
from scripts.environments.spark_recovery.scoring import Outcome, Summary, build_summary, score_answer

# Small enough for three disjoint draws of the main split's held-out pool and one of the extra-eval split's.
ITEMS_PER_DRAW = 250
REPORTED_DRAW = 0
TEMPERATURE = 0.0
# At least twice the characters of the longest canonical answer, which bound its tokens: room for a code fence or a
# sentence around the answer.
MAX_ANSWER_TOKENS = 512
MAX_CONCURRENT_REQUESTS = 32

Messages = list[dict[str, str]]
# The text of a model's reply to the messages, None when the reply holds none.
Reply = Callable[[Messages], Awaitable[str | None]]


@dataclass(frozen=True)
class ItemRecord:
    """The ``answer`` a model gave one eval item, and its score."""

    item_id: str
    scenario_id: str
    job: str
    budget: str
    answer: str
    outcome: Outcome
    score: float
    fixable: bool


@dataclass(frozen=True)
class Evaluation:
    """The records of an eval's items, in item order, and their summaries overall and per job template."""

    records: tuple[ItemRecord, ...]
    overall: Summary
    per_job: Mapping[str, Summary]


def heldout_draw(table: ReplayTable, split: ScenarioSplit, count: int, draw: int) -> list[Item]:
    """Draw ``draw`` of ``count`` items from the held-out pool: every item of ``split``'s held-out scenarios, ordered
    once by :func:`draw_number` of its id and cut into consecutive draws, so no two draws share an item. Raises when the
    pool holds fewer than ``(draw + 1) * count`` items."""
    if count < 1 or draw < 0:
        raise ValueError(f"a draw holds at least one item and draws are numbered from 0, not {count} items at {draw}")
    pool = sorted(build_items(table, scenario_ids=split.heldout), key=lambda item: draw_number(item.item_id))
    if (end := (draw + 1) * count) > len(pool):
        raise ValueError(
            f"the held-out pool holds {len(pool)} items, and draw {draw} of {count} items needs {end}: draw fewer "
            "items or an earlier draw"
        )
    return pool[end - count : end]


async def ask_concurrently[Request, Result](
    requests: Sequence[Request], ask: Callable[[Request], Awaitable[Result]], max_workers: int
) -> list[Result]:
    """What ``ask`` returns for each of ``requests``, in request order, with at most ``max_workers`` of them pending.
    An exception ``ask`` raises cancels the pending ones and propagates in an ExceptionGroup. Raises on fewer than one
    worker, which would never ask."""
    if max_workers < 1:
        raise ValueError(f"answering takes at least one worker, not {max_workers}")
    slots = asyncio.Semaphore(max_workers)

    async def bounded(request: Request) -> Result:
        async with slots:
            return await ask(request)

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(bounded(request)) for request in requests]
    return [task.result() for task in tasks]


async def answer_items(
    table: ReplayTable, items: Sequence[Item], seed: int, reply: Reply, max_workers: int = MAX_CONCURRENT_REQUESTS
) -> list[str]:
    """Each item's answer, in item order: ``reply`` to the messages showing the run ``seed`` shows, an empty answer
    when it returns None, asked through :func:`ask_concurrently` with ``max_workers``."""
    prompts = [build_messages(table, item, shown_run(table, item, seed)) for item in items]
    return [answer or "" for answer in await ask_concurrently(prompts, reply, max_workers)]


def score_answers(table: ReplayTable, items: Sequence[Item], answers: Sequence[str], seed: int) -> Evaluation:
    """The :class:`Evaluation` of ``answers``, one per item of ``items`` in order, each scored by :func:`score_answer`
    with ``seed``. Raises on no items and on a count of answers other than the count of items."""
    scores = [score_answer(table, item, answer, seed) for item, answer in zip(items, answers, strict=True)]
    jobs = [table.require_scenario(item.scenario_id).job for item in items]
    records = tuple(
        ItemRecord(item.item_id, item.scenario_id, job, item.budget, answer, score.outcome, score.score, score.fixable)
        for item, answer, score, job in zip(items, answers, scores, jobs, strict=True)
    )
    per_job = {
        job: build_summary([score for score, item_job in zip(scores, jobs, strict=True) if item_job == job])
        for job in sorted(set(jobs))
    }
    return Evaluation(records, build_summary(scores), per_job)


def build_report(model: str, seed: int, draw: int, evaluation: Evaluation) -> dict[str, object]:
    """The JSON object an eval prints: the model, the seed, the item count, the draw, the sampling settings and the
    summaries overall and per job template."""
    return {
        "model": model,
        "seed": seed,
        "items": evaluation.overall.items,
        "draw": draw,
        "sampling": {"temperature": TEMPERATURE, "max_tokens": MAX_ANSWER_TOKENS},
        "overall": asdict(evaluation.overall),
        "per_job": {job: asdict(summary) for job, summary in evaluation.per_job.items()},
    }


def save_records(records: Sequence[Any], path: Path) -> None:
    """Write ``records``, dataclass instances such as :class:`ItemRecord`, to ``path`` as JSON lines, creating its
    directory; refuses to replace a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.writelines(json.dumps(asdict(record)) + "\n" for record in records)
