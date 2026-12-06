"""SparkPilot tools for an Async GRPO environment."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal, Protocol, get_args
from uuid import uuid4

from halo.environments.episodes.episode_keys import CONTEXT_KEY
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolArgumentError, ToolParameter

SparkConfigValueType = Literal["string", "integer", "number", "boolean"]
_SPARK_CONFIG_VALUE_TYPES = get_args(SparkConfigValueType)
_SPARK_JOB_ID_KEY = "spark_job_id"


@dataclass(frozen=True)
class SparkConfigOption:
    value_type: SparkConfigValueType
    description: str
    minimum: int | float | None = None
    maximum: int | float | None = None
    choices: tuple[str | int | float | bool, ...] = ()


class SparkToolsClient(Protocol):
    async def get_summary(self, *, job_id: str) -> str: ...

    async def show_plan(self, *, job_id: str) -> str: ...

    async def set_config(self, *, job_id: str, key: str, value: Any) -> str: ...

    async def rerun(self, *, job_id: str, idempotency_key: str) -> str: ...

    async def aclose(self) -> None: ...


class SparkToolError(RuntimeError):
    """A Spark API failure with a safe message for the model."""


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
        **kwargs,
    ):
        if not callable(client_factory):
            raise TypeError("SparkPilot client_factory must be callable")
        self.config_options = _validate_config_options(config_options)
        super().__init__(tool_registry=self._build_tool_registry(), **kwargs)
        self.client = client_factory()
        missing_methods = [
            name
            for name in ("get_summary", "show_plan", "set_config", "rerun", "aclose")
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
                    name="rerun",
                    description="Rerun the current Spark job.",
                    async_handler=self._rerun,
                )
            )
        )

    def _job_id(self) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("SparkPilot tool called outside an active episode")
        context = trajectory.info.get(CONTEXT_KEY)
        job_id = context.get(_SPARK_JOB_ID_KEY) if isinstance(context, dict) else None
        if not isinstance(job_id, str) or not job_id.strip():
            raise RuntimeError("SparkPilot episode has no spark_job_id in its context")
        return job_id

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        job_id = (context or {}).get(_SPARK_JOB_ID_KEY)
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError(f"SparkPilot episodes require a nonempty {_SPARK_JOB_ID_KEY!r} context field")
        return super()._reset_single(prompt, context)

    async def _get_summary(self) -> str:
        return await self.client.get_summary(job_id=self._job_id())

    async def _show_plan(self) -> str:
        return await self.client.show_plan(job_id=self._job_id())

    async def _set_config(self, *, key: str, value: Any) -> str:
        option = self.config_options.get(key)
        if option is None:
            raise ToolArgumentError(f"set_config: key {key!r} is not allowlisted")
        _validate_config_value(option, key, value)
        return await self.client.set_config(job_id=self._job_id(), key=key, value=value)

    async def _rerun(self) -> str:
        return await self.client.rerun(job_id=self._job_id(), idempotency_key=str(uuid4()))

    def close(self) -> None:
        self._run_or_schedule(self.client.aclose())
        super().close()
