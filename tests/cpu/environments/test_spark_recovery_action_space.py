"""The Spark recovery action space: the grid's parameters, size and order, budgets compared by bytes, and the answer
text a model writes, parsed to an action and formatted back."""

import json
import re

import pytest

from scripts.environments.spark_recovery.action_space import (
    ACTION_SPACE,
    MEMORY_PARAMETER,
    ActionSpace,
    Escalate,
    Invalid,
    Reconfigure,
    configuration_key,
    memory_bytes,
)

ANSWER = {
    "spark.executor.memory": "1g",
    "spark.sql.shuffle.partitions": "32",
    "spark.sql.adaptive.enabled": "true",
    "spark.sql.autoBroadcastJoinThreshold": "-1",
    "spark.driver.maxResultSize": "64m",
}


def _reversed(configuration: dict[str, str]) -> dict[str, str]:
    return dict(reversed(configuration.items()))


def test_the_grid_holds_five_parameters_in_answer_order_and_108_configurations():
    assert list(ACTION_SPACE.parameters) == list(ANSWER)
    configurations = ACTION_SPACE.configurations()
    assert len(configurations) == 108
    assert len({configuration_key(configuration) for configuration in configurations}) == 108


def test_grid_order_varies_the_first_parameter_slowest():
    configurations = ACTION_SPACE.configurations()
    assert configurations[0] == {name: values[0] for name, values in ACTION_SPACE.parameters.items()}
    assert configurations[1] == {**configurations[0], "spark.driver.maxResultSize": "1g"}
    assert configurations[-1] == {name: values[-1] for name, values in ACTION_SPACE.parameters.items()}
    assert [configuration[MEMORY_PARAMETER] for configuration in configurations[::36]] == ["512m", "1g", "2g"]


def test_budgets_compare_by_bytes_not_by_spelling():
    space = ActionSpace({MEMORY_PARAMETER: ("2g", "512m", "1g")})
    assert (memory_bytes("512m"), memory_bytes("1g"), memory_bytes("2g")) == (512 * 2**20, 2**30, 2 * 2**30)
    assert space.budgets == ("512m", "1g", "2g")
    assert space.is_within_budget({MEMORY_PARAMETER: "512m"}, "1g"), "512m sorts after 1g as text"
    assert not space.is_within_budget({MEMORY_PARAMETER: "1g"}, "512m")
    assert space.is_within_budget({MEMORY_PARAMETER: "1g"}, "1g")
    assert not space.is_within_budget({MEMORY_PARAMETER: "2g"}, "1g")
    with pytest.raises(ValueError, match=r"budget '3g' is not one of the spark.executor.memory values"):
        space.is_within_budget({MEMORY_PARAMETER: "1g"}, "3g")


@pytest.mark.parametrize("size", ["1.5g", "512", "1G", "2t", " 1g", "g"])
def test_a_memory_size_is_a_whole_number_of_megabytes_or_gigabytes(size):
    with pytest.raises(ValueError, match="is not <int>m or <int>g"):
        memory_bytes(size)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"spark.sql.shuffle.partitions": ("4",)}, "holds spark.executor.memory"),
        ({MEMORY_PARAMETER: ()}, "distinct non-empty lowercase strings"),
        ({MEMORY_PARAMETER: ("1g", "1g")}, "distinct non-empty lowercase strings"),
        ({MEMORY_PARAMETER: ("1G",)}, "distinct non-empty lowercase strings"),
        ({MEMORY_PARAMETER: "1g"}, "distinct non-empty lowercase strings"),
        ({MEMORY_PARAMETER: ("1g",), "spark.sql.shuffle.partitions": (32,)}, "distinct non-empty lowercase strings"),
        ({MEMORY_PARAMETER: ("1024m", "1g")}, "two of one size"),
        ({MEMORY_PARAMETER: ("1g", "lots")}, "is not <int>m or <int>g"),
    ],
    ids=["no-memory", "no-value", "repeated", "uppercase", "a-string", "a-number", "one-size-twice", "not-a-size"],
)
def test_an_action_space_refuses_a_malformed_grid(parameters, message):
    with pytest.raises(ValueError, match=message):
        ActionSpace(parameters)


def test_validating_a_configuration_puts_it_in_parameter_order():
    assert list(ACTION_SPACE.validate_configuration(_reversed(ANSWER))) == list(ACTION_SPACE.parameters)


def test_a_configuration_key_ignores_parameter_order():
    assert configuration_key(_reversed(ANSWER)) == configuration_key(ANSWER)
    assert configuration_key({**ANSWER, MEMORY_PARAMETER: "2g"}) != configuration_key(ANSWER)


def test_answer_values_normalize_to_the_grids_lowercase_strings():
    text = json.dumps(
        {
            "spark.executor.memory": "1G",
            "spark.sql.shuffle.partitions": 32,
            "spark.sql.adaptive.enabled": True,
            "spark.sql.autoBroadcastJoinThreshold": -1,
            "spark.driver.maxResultSize": "64M",
        }
    )
    assert ACTION_SPACE.parse_answer(text) == Reconfigure(ANSWER)


def test_the_first_object_is_the_answer_whatever_text_surrounds_it():
    text = "The shuffle runs on too few partitions.\n" + json.dumps(ANSWER) + '\nNot {"action": "escalate"}.'
    assert ACTION_SPACE.parse_answer(text) == Reconfigure(ANSWER)
    assert ACTION_SPACE.parse_answer('No configuration fits: {"action": "escalate"} is my answer.') == Escalate()


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Raise the executor memory.", "holds no JSON object"),
        ("{spark.executor.memory: 1g}", "does not decode"),
        (json.dumps(ANSWER)[:-1], "does not decode"),
        ('{"a": ' * 100_000 + "1" + "}" * 100_000, "does not decode"),
        (json.dumps({**ANSWER, "spark.sql.shuffle.partitions": 32.0}), "not a string, an integer or a boolean"),
        (json.dumps({**ANSWER, "spark.sql.shuffle.partitions": None}), "not a string, an integer or a boolean"),
        (json.dumps({**ANSWER, "spark.sql.shuffle.partitions": ["32"]}), "not a string, an integer or a boolean"),
        (json.dumps({**ANSWER, "spark.sql.shuffle.partitions": {"n": 32}}), "not a string, an integer or a boolean"),
        (json.dumps({**ANSWER, "spark.sql.shuffle.partitions": 64}), r"partitions = '64' is not one of"),
        (json.dumps({**ANSWER, "spark.sql.shuffle.partitions": "64"}), r"partitions = '64' is not one of"),
        (json.dumps({**ANSWER, "spark.sql.adaptive.enabled": 1}), r"enabled = '1' is not one of"),
        (json.dumps({**ANSWER, MEMORY_PARAMETER: "4g"}), r"memory = '4g' is not one of"),
        (json.dumps({k: v for k, v in ANSWER.items() if k != MEMORY_PARAMETER}), r"lacks \['spark.executor.memory'\]"),
        (json.dumps({**ANSWER, "spark.executor.cores": "4"}), r"off the action space: \['spark.executor.cores'\]"),
        ('{"action": "ESCALATE"}', r"lacks \["),
        ('{"action": "escalate", "because": "memory"}', r"lacks \["),
    ],
    ids=[
        "no-object",
        "unquoted",
        "truncated",
        "nested-too-deep",
        "float",
        "null",
        "list",
        "object",
        "integer-off-grid",
        "string-off-grid",
        "integer-for-a-boolean",
        "memory-off-grid",
        "missing-parameter",
        "unknown-parameter",
        "escalate-in-capitals",
        "escalate-with-more",
    ],
)
def test_an_answer_off_the_contract_is_invalid_with_its_reason(text, reason):
    action = ACTION_SPACE.parse_answer(text)
    assert isinstance(action, Invalid), action
    assert re.search(reason, action.reason), action.reason


def test_the_canonical_answer_holds_every_parameter_in_order_as_a_string():
    assert ACTION_SPACE.format_action(Reconfigure(_reversed(ANSWER))) == (
        '{"spark.executor.memory": "1g", "spark.sql.shuffle.partitions": "32", "spark.sql.adaptive.enabled": "true", '
        '"spark.sql.autoBroadcastJoinThreshold": "-1", "spark.driver.maxResultSize": "64m"}'
    )
    assert ACTION_SPACE.format_action(Escalate()) == '{"action": "escalate"}'
    with pytest.raises(ValueError, match="has no answer text"):
        ACTION_SPACE.format_action(Invalid("the answer holds no JSON object"))
    with pytest.raises(ValueError, match=r"memory = '4g' is not one of"):
        ACTION_SPACE.format_action(Reconfigure({**ANSWER, MEMORY_PARAMETER: "4g"}))


def test_parsing_a_formatted_action_gives_it_back_over_the_whole_grid():
    for configuration in ACTION_SPACE.configurations():
        answer = ACTION_SPACE.format_action(Reconfigure(configuration))
        assert ACTION_SPACE.parse_answer(answer) == Reconfigure(configuration)
    assert ACTION_SPACE.parse_answer(ACTION_SPACE.format_action(Escalate())) == Escalate()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
