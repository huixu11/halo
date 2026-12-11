"""The SparkPilot report card: five separate measures of a set of episodes (fixed, escalated or not, wrong results,
speed, resources, reruns and tool calls), the run's own training score, and a composite score with the weights of the
team plan's reward (section 7.4), each with a bootstrap interval and by job and by what made the job fail."""

from __future__ import annotations

import random
import statistics
from collections.abc import Callable, Sequence

from halo.environments.tasks.sparkpilot_service.evaluate import SLOW_FIXED_FACTOR
from scripts.environments.sparkpilot_eval.episode_outcomes import EpisodeOutcome, smallest_executor_resource

FIXED = "fixed"
# An escalation of a job that no code and config within its memory budget fixes: the right call.
ESCALATED = "escalated"
WRONG_RESULT = "wrong_result"
UNFINISHED = "unfinished"
NOT_FIXED = "not_fixed"
# An escalation of a job that a change within its memory budget fixes.
FALSE_ESCALATION = "false_escalation"
ENDINGS = (FIXED, ESCALATED, WRONG_RESULT, UNFINISHED, NOT_FIXED, FALSE_ESCALATION)
# Correctness, performance, efficiency, tool use: the team plan's first reward weights, to be tuned on results.
COMPOSITE_WEIGHTS = {"correct": 0.45, "performance": 0.30, "efficiency": 0.15, "tool_use": 0.10}
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_COVERAGE = 0.95
NO_FAULT = "none"
CONFIG_START = "config"
FAULT_START = "fault"
# The task of a start that ran correctly but slowly, and its start cause.
SLOW = "slow"

Statistic = Callable[[Sequence[EpisodeOutcome]], float | None]


def _sped_up(episode: EpisodeOutcome) -> bool:
    return bool(
        episode.final_job_wall_s
        and episode.best_job_wall_s
        and episode.final_job_wall_s <= SLOW_FIXED_FACTOR * episode.best_job_wall_s
    )


def ending(episode: EpisodeOutcome) -> str:
    """How the episode ended; exactly one of ``ENDINGS``. A slow start, which runs correctly already, ends fixed only
    with its last rerun within ``SLOW_FIXED_FACTOR`` of the best time, as ``sparkpilot_service/evaluate.py`` counts
    it, and not fixed otherwise."""
    if episode.escalated:
        return FALSE_ESCALATION if episode.fixable else ESCALATED
    if episode.final_correct:
        if not episode.completed:
            return UNFINISHED
        return NOT_FIXED if episode.task == SLOW and not _sped_up(episode) else FIXED
    return WRONG_RESULT if episode.final_status == "success" else NOT_FIXED


def speed_ratio(episode: EpisodeOutcome) -> float | None:
    """The job's best recorded time over the last rerun's, capped at 1; of a fixed episode. ``None`` when either
    time is missing: the Spark service has no best time for a job none of whose cells succeeds in most runs, and
    ``sparkpilot_score`` then pays the base 0.5 with no speed part."""
    if not episode.best_job_wall_s or not episode.final_job_wall_s:
        return None
    return min(1.0, episode.best_job_wall_s / episode.final_job_wall_s)


def tool_call_accuracy(episode: EpisodeOutcome) -> float | None:
    """The share of the episode's tool calls that ran without an error; 1 with no call, ``None`` when the run's
    file does not say."""
    if not episode.tool_calls:
        return 1.0
    if episode.successful_tool_calls is None:
        return None
    return episode.successful_tool_calls / episode.tool_calls


def efficiency(episode: EpisodeOutcome) -> float:
    """Half for a small executor (the grid's smallest over the one used), half for few reruns (1 over their count);
    of a fixed episode."""
    return 0.5 * smallest_executor_resource() / episode.resource + 0.5 / episode.reruns


def composite_score(episode: EpisodeOutcome) -> float | None:
    """1 for a right escalation, as the training score pays it; else 0 unless the episode is fixed: a wrong or missing
    result earns nothing from speed or thrift. ``None`` for a fixed episode whose speed ratio or tool accuracy is
    unknown: the score is not reported with a part left out."""
    if ending(episode) == ESCALATED:
        return 1.0
    if ending(episode) != FIXED:
        return 0.0
    performance, tool_use = speed_ratio(episode), tool_call_accuracy(episode)
    if performance is None or tool_use is None:
        return None
    parts = {
        "correct": 1.0,
        "performance": performance,
        "efficiency": efficiency(episode),
        "tool_use": tool_use,
    }
    return sum(COMPOSITE_WEIGHTS[name] * value for name, value in parts.items())


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _fixed(episodes: Sequence[EpisodeOutcome]) -> list[EpisodeOutcome]:
    return [e for e in episodes if ending(e) == FIXED]


def fix_rate(episodes: Sequence[EpisodeOutcome]) -> float | None:
    return _mean([ending(e) == FIXED for e in episodes])


def mean_speed_ratio(episodes: Sequence[EpisodeOutcome]) -> float | None:
    """Over the fixed episodes that have both times; ``fixed_without_time`` counts the ones left out."""
    ratios = [speed_ratio(e) for e in _fixed(episodes)]
    return _mean([ratio for ratio in ratios if ratio is not None])


def fixed_without_time(episodes: Sequence[EpisodeOutcome]) -> int:
    """How many fixed episodes have no speed ratio, so are in neither its mean nor a composite score."""
    return sum(speed_ratio(e) is None for e in _fixed(episodes))


def mean_training_score(episodes: Sequence[EpisodeOutcome]) -> float | None:
    return _mean([e.score for e in episodes])


def mean_composite_score(episodes: Sequence[EpisodeOutcome]) -> float | None:
    scores = [composite_score(e) for e in episodes]
    return None if None in scores else _mean(scores)


def overall_tool_call_accuracy(episodes: Sequence[EpisodeOutcome]) -> float | None:
    """Calls that ran without an error over all calls; ``None`` with no call, or when an episode does not say."""
    calls = sum(e.tool_calls for e in episodes)
    if not calls or any(e.successful_tool_calls is None for e in episodes):
        return None
    return sum(e.successful_tool_calls for e in episodes) / calls


def bootstrap_interval(
    episodes: Sequence[EpisodeOutcome], statistic: Statistic, *, seed: int = 0
) -> tuple[float, float] | None:
    """The percentile interval of ``statistic`` over resamples of the episodes; ``None`` when it has no value on
    them. A resample on which it has no value (no fixed episode drawn) is left out."""
    if not episodes or statistic(episodes) is None:
        return None
    rng = random.Random(seed)
    draws = (statistic(rng.choices(episodes, k=len(episodes))) for _ in range(BOOTSTRAP_RESAMPLES))
    values = sorted(v for v in draws if v is not None)
    tail = (1 - BOOTSTRAP_COVERAGE) / 2
    return values[int(tail * len(values))], values[min(len(values) - 1, int((1 - tail) * len(values)))]


def summarize(episodes: Sequence[EpisodeOutcome], *, seed: int = 0) -> dict[str, object]:
    """One row of the report card. A mean over fixed episodes is ``None`` when none is fixed; the composite score
    is ``None`` when a fixed episode lacks one of its parts."""
    fixed = _fixed(episodes)
    summary: dict[str, object] = {"n": len(episodes)}
    summary.update({f"{name}_rate": _mean([ending(e) == name for e in episodes]) for name in ENDINGS})
    summary.update(
        speed_ratio=mean_speed_ratio(episodes),
        fixed_without_time=fixed_without_time(episodes),
        resource=_mean([e.resource for e in fixed]),
        reruns=_mean([e.reruns for e in episodes]),
        config_changes=_mean([e.config_changes for e in episodes]),
        rewrite_changes=_mean([e.rewrite_changes for e in episodes]),
        tool_calls=_mean([e.tool_calls for e in episodes]),
        tool_call_accuracy=overall_tool_call_accuracy(episodes),
        training_score=mean_training_score(episodes),
        composite_score=mean_composite_score(episodes),
    )
    for name, statistic in (
        ("fixed_rate", fix_rate),
        ("speed_ratio", mean_speed_ratio),
        ("training_score", mean_training_score),
        ("composite_score", mean_composite_score),
    ):
        summary[f"{name}_interval"] = bootstrap_interval(episodes, statistic, seed=seed)
    return summary


def start_cause(episode: EpisodeOutcome) -> str:
    """Whether the job started slow, or first failed on its config or on an injected fault."""
    if episode.task == SLOW:
        return SLOW
    return CONFIG_START if episode.start_fault == NO_FAULT else FAULT_START


def report_card(episodes: Sequence[EpisodeOutcome], *, seed: int = 0) -> dict[str, dict[str, object]]:
    """``summarize`` over all the episodes, then per job, then per start cause, keyed ``all``, ``job:<name>`` and
    ``start:<cause>``."""
    groups: dict[str, list[EpisodeOutcome]] = {"all": list(episodes)}
    for prefix, key in (("job", lambda e: e.job), ("start", start_cause)):
        for name in sorted({key(e) for e in episodes}):
            groups[f"{prefix}:{name}"] = [e for e in episodes if key(e) == name]
    return {name: summarize(group, seed=seed) for name, group in groups.items()}


def _cell(value: object, interval: object = None) -> str:
    if value is None:
        return "n/a"
    text = f"{value:.3f}" if isinstance(value, float) else str(value)
    return f"{text} [{interval[0]:.3f}, {interval[1]:.3f}]" if interval else text


def format_report(cards: dict[str, dict[str, dict[str, object]]]) -> str:
    """A Markdown table, one row per policy and group; ``cards`` maps a policy's name to its ``report_card``."""
    columns = (
        ("n", "n"),
        ("fixed", "fixed_rate"),
        ("escalated", "escalated_rate"),
        ("wrong result", "wrong_result_rate"),
        ("unfinished", "unfinished_rate"),
        ("not fixed", "not_fixed_rate"),
        ("false escalation", "false_escalation_rate"),
        ("speed ratio", "speed_ratio"),
        ("resource", "resource"),
        ("reruns", "reruns"),
        ("tool calls", "tool_calls"),
        ("tool accuracy", "tool_call_accuracy"),
        ("training score", "training_score"),
        ("composite score", "composite_score"),
    )
    lines = [
        "| policy | group | " + " | ".join(title for title, _ in columns) + " |",
        "|" + "---|" * (len(columns) + 2),
    ]
    for policy, card in cards.items():
        for group, summary in card.items():
            cells = [_cell(summary[key], summary.get(f"{key}_interval")) for _, key in columns]
            lines.append(f"| {policy} | {group} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
