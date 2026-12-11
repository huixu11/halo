"""SparkPilot tools for an Async GRPO environment."""

import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal, Protocol, get_args
from uuid import uuid4

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.tools.definitions import (
    MALFORMED_LITERAL_ERRORS,
    NativeTool,
    NativeToolRegistry,
    ToolArgumentError,
    ToolParameter,
)

SparkConfigValueType = Literal["string", "integer", "number", "boolean"]
_SPARK_CONFIG_VALUE_TYPES = get_args(SparkConfigValueType)
_SPARK_JOB_ID_KEY = "spark_job_id"
# One id per episode: rollouts of a GRPO group share a row, so they share spark_job_id, and the
# Spark service keeps their configs and reruns apart by this id.
_SPARK_SESSION_ID_KEY = "spark_session_id"
# Set when a tool call hit a SparkInfraError: the episode is graded invalid, not 0.
_SPARK_INFRA_ERROR_KEY = "spark_infra_error"
# Set when escalate succeeded: the turn's step ends the episode as completed.
_SPARK_ESCALATED_KEY = "spark_escalated"
# The client's outcome() of an ended episode; its name has no leading ``_``, so grading keeps it on the trajectory.
SPARK_OUTCOME_KEY = "spark_outcome"


@dataclass(frozen=True)
class SparkConfigOption:
    value_type: SparkConfigValueType
    description: str
    minimum: int | float | None = None
    maximum: int | float | None = None
    choices: tuple[str | int | float | bool, ...] = ()


class SparkToolsClient(Protocol):
    async def get_summary(self, *, job_id: str, session_id: str) -> str: ...

    async def show_plan(self, *, job_id: str, session_id: str) -> str: ...

    async def inspect_skew(self, *, job_id: str, session_id: str) -> str: ...

    async def set_config(self, *, job_id: str, session_id: str, key: str, value: Any) -> str: ...

    async def apply_rewrite(self, *, job_id: str, session_id: str, rewrite: str) -> str: ...

    async def rerun(self, *, job_id: str, session_id: str, idempotency_key: str) -> str: ...

    async def escalate(self, *, job_id: str, session_id: str, reason: str) -> str: ...

    async def release(self, *, session_id: str) -> None: ...

    async def aclose(self) -> None: ...

    def outcome(self, *, job_id: str, session_id: str) -> Mapping[str, Any]:
        """The episode's result for the reward: at least ``final_correct`` (bool), ``final_job_wall_s`` and
        ``best_job_wall_s`` (seconds or None); ``escalated`` and ``fixable`` (bool) when escalation is graded."""
        ...


class SparkToolError(RuntimeError):
    """A Spark API failure with a safe message for the model."""


class SparkInfraError(SparkToolError):
    """A failure of the Spark service, not the model's (unknown job, no recorded run, Spark did not start).
    The model still sees the message; the episode is graded invalid so it leaves the GRPO baseline."""


def sparkpilot_score(outcome: Mapping[str, Any]) -> float:
    """A failed start: an escalation scores 1 when no code and config within the job's budget fixes it, else 0;
    otherwise 0 unless the last rerun succeeded with the correct result, then 0.5 plus up to 0.5 for its speed
    relative to the best time any correct code and config within the budget reaches. A slow start (``task`` is
    ``"slow"``) already runs correctly, so only the time gained counts: 0.5 times the share of the gap between
    the start cell's median time and the best that the last correct rerun closed, and 0 for an escalation."""
    if outcome.get("task") == "slow":
        start, best = outcome["start_cell_job_wall_s"], outcome["best_job_wall_s"]
        if not start > best:
            raise ValueError(f"a slow start must take longer than the best time, got {start} and {best}")
        final = outcome.get("final_job_wall_s")
        if outcome.get("escalated") or not outcome.get("final_correct") or not final:
            return 0.0
        return 0.5 * min(1.0, max(0.0, (start - final) / (start - best)))
    if outcome.get("escalated"):
        return 0.0 if outcome.get("fixable", True) else 1.0
    if not outcome.get("final_correct"):
        return 0.0
    best, final = outcome.get("best_job_wall_s"), outcome.get("final_job_wall_s")
    if not best or not final:  # no time to compare against
        return 0.5
    return 0.5 + 0.5 * min(1.0, best / final)


def resolve_config_value(value_type: SparkConfigValueType, value: Any) -> Any:
    """The ``set_config`` value a tool call meant. Text is read by the option's type: an ``integer`` or ``number``
    option takes the JSON number it spells, a ``boolean`` option ``true`` or ``false`` in any case. Any other value is
    returned as given, for the type check to accept or refuse. A tool parser that types arguments from the schema
    passes ``value`` as text, since its schema declares no type."""
    if value_type == "string" or not isinstance(value, str):
        return value
    text = value.strip()
    if value_type == "boolean":
        return {"true": True, "false": False}.get(text.lower(), value)
    with suppress(*MALFORMED_LITERAL_ERRORS):
        number = json.loads(text)
        if type(number) is int or (type(number) is float and isfinite(number)):
            return number
    return value


def _validate_config_value(option: SparkConfigOption, key: str, value: Any) -> None:
    matches_type = {
        "string": lambda: isinstance(value, str),
        "integer": lambda: type(value) is int,
        "number": lambda: type(value) in (int, float) and isfinite(value),
        "boolean": lambda: type(value) is bool,
    }[option.value_type]()
    if not matches_type:
        raise ToolArgumentError(f"set_config: {key} must be {option.value_type}, got {type(value).__name__}")
    if option.minimum is not None and value < option.minimum:
        raise ToolArgumentError(f"set_config: {key} must be at least {option.minimum}")
    if option.maximum is not None and value > option.maximum:
        raise ToolArgumentError(f"set_config: {key} must be at most {option.maximum}")
    if option.choices and value not in option.choices:
        raise ToolArgumentError(f"set_config: {key} must be one of {option.choices}")


def _validate_config_options(
    config_options: Mapping[str, SparkConfigOption],
) -> dict[str, SparkConfigOption]:
    if not config_options:
        raise ValueError("SparkPilot requires at least one allowlisted config option")

    validated = dict(config_options)
    for key, option in validated.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"SparkPilot config option names must be nonempty strings, got {key!r}")
        if not isinstance(option, SparkConfigOption):
            raise TypeError(f"SparkPilot config option {key!r} must be a SparkConfigOption")
        if option.value_type not in _SPARK_CONFIG_VALUE_TYPES:
            raise ValueError(f"SparkPilot config option {key!r} has unsupported type {option.value_type!r}")
        if not isinstance(option.description, str) or not option.description.strip():
            raise ValueError(f"SparkPilot config option {key!r} needs a nonempty description")
        for bound_name in ("minimum", "maximum"):
            bound = getattr(option, bound_name)
            if bound is not None and (
                option.value_type not in ("integer", "number")
                or isinstance(bound, bool)
                or not isinstance(bound, int | float)
                or (option.value_type == "integer" and type(bound) is not int)
                or not isfinite(bound)
            ):
                raise ValueError(f"SparkPilot config option {key!r} has invalid {bound_name} {bound!r}")
        if option.minimum is not None and option.maximum is not None and option.minimum > option.maximum:
            raise ValueError(f"SparkPilot config option {key!r} has minimum above maximum")
        for choice in option.choices:
            _validate_config_value(option, key, choice)
    return validated


def _validate_rewrite_options(rewrite_options: Sequence[str]) -> list[str]:
    """Returns the names in order with duplicates dropped."""
    names = list(dict.fromkeys(rewrite_options))
    if "none" not in names:
        raise ValueError("SparkPilot rewrite_options must include 'none', the original code")
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"SparkPilot rewrite names must be nonempty strings, got {name!r}")
    return names


def _describe_config_option(key: str, option: SparkConfigOption) -> str:
    details = [option.description, f"type {option.value_type}"]
    if option.minimum is not None:
        details.append(f"minimum {option.minimum}")
    if option.maximum is not None:
        details.append(f"maximum {option.maximum}")
    if option.choices:
        details.append(f"choices {option.choices!r}")
    return f"{key}: {', '.join(details)}"


class SparkPilotEnvironment(AsyncNativeToolUseEnvironment):
    def __init__(
        self,
        *,
        client_factory: Callable[[], SparkToolsClient],
        config_options: Mapping[str, SparkConfigOption],
        rewrite_options: Sequence[str],
        **kwargs,
    ):
        """``rewrite_options`` is every rewrite name of every job, ``'none'`` included; the client still refuses a
        name off the active job's own menu."""
        if not callable(client_factory):
            raise TypeError("SparkPilot client_factory must be callable")
        self.config_options = _validate_config_options(config_options)
        self.rewrite_options = _validate_rewrite_options(rewrite_options)
        super().__init__(tool_registry=self._build_tool_registry(), **kwargs)
        self.client = client_factory()
        missing_methods = [
            name
            for name in (
                "get_summary",
                "show_plan",
                "inspect_skew",
                "set_config",
                "apply_rewrite",
                "rerun",
                "escalate",
                "release",
                "aclose",
                "outcome",
            )
            if not callable(getattr(self.client, name, None))
        ]
        if missing_methods:
            raise TypeError(f"SparkToolsClient is missing callable methods: {missing_methods}")

    def _build_tool_registry(self) -> NativeToolRegistry:
        keys = sorted(self.config_options)
        option_descriptions = "; ".join(_describe_config_option(key, self.config_options[key]) for key in keys)
        return (
            NativeToolRegistry()
            .register(
                NativeTool(
                    name="get_summary",
                    description="Get the current Spark job summary.",
                    async_handler=self._get_summary,
                )
            )
            .register(
                NativeTool(
                    name="show_plan",
                    description="Show the current Spark job plan.",
                    async_handler=self._show_plan,
                )
            )
            .register(
                NativeTool(
                    name="inspect_skew",
                    description="Show the key distribution of the job's main shuffle and the last run's task-time spread.",
                    async_handler=self._inspect_skew,
                )
            )
            .register(
                NativeTool(
                    name="set_config",
                    description="Set one allowlisted Spark job config value.",
                    parameters=[
                        ToolParameter(
                            name="key",
                            type="string",
                            description=f"Allowlisted config key. {option_descriptions}",
                            enum=keys,
                        ),
                        ToolParameter(
                            name="value",
                            type=None,
                            description="Value matching the selected key's type and limits.",
                        ),
                    ],
                    async_handler=self._set_config,
                )
            )
            .register(
                NativeTool(
                    name="apply_rewrite",
                    description="Switch the job's code to one of its rewrites, listed by get_summary ('none' = original).",
                    parameters=[
                        ToolParameter(
                            name="rewrite",
                            type="string",
                            description="A rewrite name listed by get_summary, or 'none'.",
                            enum=self.rewrite_options,
                        ),
                    ],
                    async_handler=self._apply_rewrite,
                )
            )
            .register(
                NativeTool(
                    name="rerun",
                    description="Rerun the current Spark job.",
                    async_handler=self._rerun,
                )
            )
            .register(
                NativeTool(
                    name="escalate",
                    description="Hand the job to a person and end the episode, when no change within the job's "
                    "budget can make it produce its correct result.",
                    parameters=[
                        ToolParameter(
                            name="reason",
                            type="string",
                            description="Why no fix within the budget exists, from the evidence gathered.",
                        ),
                    ],
                    async_handler=self._escalate,
                )
            )
        )

    def _spark_ids(self) -> dict[str, str]:
        """The client's ``job_id`` and ``session_id`` keyword arguments for the active episode."""
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("SparkPilot tool called outside an active episode")
        return self._trajectory_ids(trajectory)

    @staticmethod
    def _trajectory_ids(trajectory: Trajectory) -> dict[str, str]:
        context = trajectory.info.get(CONTEXT_KEY)
        job_id = context.get(_SPARK_JOB_ID_KEY) if isinstance(context, dict) else None
        if not isinstance(job_id, str) or not job_id.strip():
            raise RuntimeError("SparkPilot episode has no spark_job_id in its context")
        return {"job_id": job_id, "session_id": trajectory.info[_SPARK_SESSION_ID_KEY]}

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        job_id = (context or {}).get(_SPARK_JOB_ID_KEY)
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError(f"SparkPilot episodes require a nonempty {_SPARK_JOB_ID_KEY!r} context field")
        trajectory = super()._reset_single(prompt, context)
        trajectory.info[_SPARK_SESSION_ID_KEY] = uuid4().hex
        return trajectory

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        session_id = trajectory.info.get(_SPARK_SESSION_ID_KEY) if trajectory is not None else None
        if session_id is not None:
            self._run_or_schedule(self.client.release(session_id=session_id))
        super()._release_episode(episode_id)

    async def _call(self, method: Callable[..., Any], **kwargs: Any) -> str:
        """One client call for the active episode; a SparkInfraError marks the episode before the protocol turns
        the error into the tool result."""
        ids = self._spark_ids()
        try:
            return await method(**ids, **kwargs)
        except SparkInfraError as e:
            trajectory = self.active_trajectory()
            if trajectory is not None:
                trajectory.info[_SPARK_INFRA_ERROR_KEY] = str(e)
            raise

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        """Also ends the episode, completed, once escalate succeeded."""
        outcome = await super()._step_single_async(trajectory, action, context)
        if not outcome.done and outcome.trajectory.info.get(_SPARK_ESCALATED_KEY):
            outcome.trajectory.info[COMPLETED_KEY] = True
            return outcome._replace(done=True)
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """Graded on the last rerun (sparkpilot_score); runs before the episode is released, so the client still
        holds its session. Every episode keeps the outcome the client gives under SPARK_OUTCOME_KEY, an unfinished
        one too."""
        completed = trajectory.info.get(COMPLETED_KEY)
        infra_error = trajectory.info.get(_SPARK_INFRA_ERROR_KEY)
        if completed and not infra_error:
            try:
                outcome = self._record_outcome(trajectory)
            except SparkInfraError as e:
                return self._invalid_grade(trajectory, f"Spark service error: {e}")
            return EpisodeGrade(sparkpilot_score(outcome))
        # These grades never read the outcome, so one the client cannot give leaves them as they stand.
        with suppress(SparkToolError):
            self._record_outcome(trajectory)
        if not completed:
            return EpisodeGrade(0.0)
        return self._invalid_grade(trajectory, f"Spark service error: {infra_error}")

    def _record_outcome(self, trajectory: Trajectory) -> dict[str, Any]:
        """The client's outcome() of the episode, kept under SPARK_OUTCOME_KEY."""
        outcome = dict(self.client.outcome(**self._trajectory_ids(trajectory)))
        trajectory.info[SPARK_OUTCOME_KEY] = outcome
        return outcome

    async def _get_summary(self) -> str:
        return await self._call(self.client.get_summary)

    async def _show_plan(self) -> str:
        return await self._call(self.client.show_plan)

    async def _inspect_skew(self) -> str:
        return await self._call(self.client.inspect_skew)

    async def _apply_rewrite(self, *, rewrite: str) -> str:
        return await self._call(self.client.apply_rewrite, rewrite=rewrite)

    async def _set_config(self, *, key: str, value: Any) -> str:
        option = self.config_options.get(key)
        if option is None:
            raise ToolArgumentError(f"set_config: key {key!r} is not allowlisted")
        value = resolve_config_value(option.value_type, value)
        _validate_config_value(option, key, value)
        return await self._call(self.client.set_config, key=key, value=value)

    async def _rerun(self) -> str:
        return await self._call(self.client.rerun, idempotency_key=str(uuid4()))

    async def _escalate(self, *, reason: str) -> str:
        if not isinstance(reason, str) or not reason.strip():
            raise ToolArgumentError("escalate: reason must be a nonempty string")
        text = await self._call(self.client.escalate, reason=reason)
        self.active_trajectory().info[_SPARK_ESCALATED_KEY] = True
        return text

    def close(self) -> None:
        self._run_or_schedule(self.client.aclose())
        super().close()
