"""The Spark recovery action space: the grid of Spark configurations an answer picks from, its executor-memory
budgets, and the actions an answer text parses to and is formatted from."""

from __future__ import annotations

import functools
import itertools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

MEMORY_PARAMETER = "spark.executor.memory"
CORES_PARAMETER = "spark.executor.cores"
FIXED_PARAMETERS = {
    MEMORY_PARAMETER: ("512m", "1g", "2g"),
    "spark.sql.shuffle.partitions": ("4", "32", "200"),
    "spark.sql.adaptive.enabled": ("false", "true"),
    "spark.sql.autoBroadcastJoinThreshold": ("-1", "10m", "512m"),
    "spark.driver.maxResultSize": ("64m", "1g"),
}
CANDIDATE_PARAMETERS = {CORES_PARAMETER: ("1", "2", "4")}
ESCALATE_ANSWER = {"action": "escalate"}


@functools.cache
def memory_bytes(size: str) -> int:
    """The bytes of a Spark memory size spelled ``<int>m`` or ``<int>g``; raises on any other spelling."""
    match = re.fullmatch(r"([0-9]+)([mg])", size)
    if match is None:
        raise ValueError(f"memory size {size!r} is not <int>m or <int>g")
    number, unit = match.groups()
    return int(number) * 1024 ** (2 if unit == "m" else 3)


def configuration_key(configuration: Mapping[str, str]) -> str:
    """A configuration's stable key: its compact JSON with the parameter names sorted, whatever their order."""
    return json.dumps(dict(configuration), sort_keys=True, separators=(",", ":"))


def _grid_value(value: object) -> str | None:
    """A JSON answer value as the grid spells it: a string lowercased, an integer or a boolean as JSON writes it
    (``32`` is ``"32"``, ``true`` is ``"true"``); None for a float, null, list or object."""
    if isinstance(value, str):
        return value.lower()
    if isinstance(value, int):
        return json.dumps(value)
    return None


@dataclass(frozen=True)
class Reconfigure:
    """An answer naming a configuration of the action space."""

    configuration: Mapping[str, str]


@dataclass(frozen=True)
class Escalate:
    """An answer saying that no configuration within the budget can make the job succeed."""


@dataclass(frozen=True)
class Invalid:
    """An answer that names no action, and why."""

    reason: str


Action = Reconfigure | Escalate | Invalid


@dataclass(frozen=True)
class ActionSpace:
    """The configuration grid: ``parameters`` maps each parameter, in answer order, to its allowed values, each a
    distinct non-empty lowercase string. It holds :data:`MEMORY_PARAMETER`, whose values are the budgets, compared by
    their size in bytes."""

    parameters: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Mapping) or MEMORY_PARAMETER not in self.parameters:
            raise ValueError(f"an action space maps parameters to values and holds {MEMORY_PARAMETER}")
        for name, values in self.parameters.items():
            if not (
                isinstance(values, list | tuple)
                and values
                and all(isinstance(value, str) and value and value == value.lower() for value in values)
                and len(set(values)) == len(values)
            ):
                raise ValueError(f"{name} allows {values!r}: allowed values are distinct non-empty lowercase strings")
        sizes = [memory_bytes(value) for value in self.parameters[MEMORY_PARAMETER]]
        if len(set(sizes)) < len(sizes):
            raise ValueError(f"{MEMORY_PARAMETER} allows {self.parameters[MEMORY_PARAMETER]}, two of one size")
        parameters = {name: tuple(values) for name, values in self.parameters.items()}
        object.__setattr__(self, "parameters", MappingProxyType(parameters))

    def configurations(self) -> list[dict[str, str]]:
        """Every configuration in grid order: the first parameter varies slowest, the last fastest."""
        names = list(self.parameters)
        return [dict(zip(names, values, strict=True)) for values in itertools.product(*self.parameters.values())]

    def validate_configuration(self, configuration: Mapping[str, str]) -> dict[str, str]:
        """``configuration`` reordered to parameter order; raises unless it holds exactly the action space's parameters,
        each at one of its allowed values."""
        if not isinstance(configuration, Mapping):
            raise ValueError(f"a configuration maps parameters to values, not a {type(configuration).__name__}")
        if missing := [name for name in self.parameters if name not in configuration]:
            raise ValueError(f"the configuration lacks {missing}")
        if unknown := [name for name in configuration if name not in self.parameters]:
            raise ValueError(f"the configuration names parameters off the action space: {unknown}")
        for name, allowed in self.parameters.items():
            if configuration[name] not in allowed:
                raise ValueError(f"{name} = {configuration[name]!r} is not one of {allowed}")
        return {name: configuration[name] for name in self.parameters}

    @property
    def budgets(self) -> tuple[str, ...]:
        """The :data:`MEMORY_PARAMETER` values, smallest first."""
        return tuple(sorted(self.parameters[MEMORY_PARAMETER], key=memory_bytes))

    def validate_budget(self, budget: str) -> None:
        """Raises unless ``budget`` is one of the :data:`MEMORY_PARAMETER` values."""
        if budget not in self.parameters[MEMORY_PARAMETER]:
            raise ValueError(f"budget {budget!r} is not one of the {MEMORY_PARAMETER} values {self.budgets}")

    def is_within_budget(self, configuration: Mapping[str, str], budget: str) -> bool:
        """Whether ``configuration``'s executor memory is at most ``budget``; raises on a budget off the grid."""
        self.validate_budget(budget)
        return memory_bytes(configuration[MEMORY_PARAMETER]) <= memory_bytes(budget)

    def parse_answer(self, text: str) -> Action:
        """The action of a model's answer: the JSON object decoded from the first ``{`` of ``text``, whatever text
        surrounds it. Exactly ``{"action": "escalate"}`` escalates; any other object holds exactly the parameters, each
        value a string (lowercased), an integer or a boolean that lands on the grid. Anything else is Invalid."""
        start = text.find("{")
        if start < 0:
            return Invalid("the answer holds no JSON object")
        try:
            answer, _ = json.JSONDecoder().raw_decode(text, start)
        except (json.JSONDecodeError, RecursionError) as error:
            return Invalid(f"the JSON object does not decode: {error}")
        if answer == ESCALATE_ANSWER:
            return Escalate()
        configuration = {name: _grid_value(value) for name, value in answer.items()}
        if untyped := [name for name, value in configuration.items() if value is None]:
            return Invalid(f"{untyped} take a value that is not a string, an integer or a boolean")
        try:
            return Reconfigure(self.validate_configuration(configuration))
        except ValueError as error:
            return Invalid(str(error))

    def format_action(self, action: Action) -> str:
        """The canonical answer text of ``action``: its configuration as a JSON object in parameter order, every value
        a JSON string, or ``{"action": "escalate"}``. Raises on an Invalid action, which has no answer text."""
        match action:
            case Escalate():
                return json.dumps(ESCALATE_ANSWER)
            case Reconfigure(configuration=configuration):
                return json.dumps(self.validate_configuration(configuration))
        raise ValueError(f"{action!r} has no answer text")


def build_action_space(with_candidates: bool = False) -> ActionSpace:
    """The grid of :data:`FIXED_PARAMETERS`, with :data:`CANDIDATE_PARAMETERS` after them when ``with_candidates``."""
    return ActionSpace({**FIXED_PARAMETERS, **(CANDIDATE_PARAMETERS if with_candidates else {})})
