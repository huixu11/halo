"""The general-ability check apart from any model client, on rows copied from the pinned datasets: each task's prompt,
each grader's verdict on right, wrong and format-breaking replies, BFCL's functions as OpenAI tools, the questions a
pool leaves out, a seeded draw that holds no question twice and keeps to a cap, the report's counts, the records saved
as JSON lines, the command's flags and pinned downloads, and the logic's imports, read from their source."""

import ast
import json
import re
import sys
from decimal import Decimal
from typing import get_args

import pytest

from scripts.environments.spark_recovery.evaluation import MAX_ANSWER_TOKENS, save_records
from scripts.environments.spark_recovery.general_ability import (
    BFCL_REVISION,
    GSM8K_REVISION,
    MAX_REQUEST_CHARACTERS,
    MMLU_REVISION,
    QUESTIONS_PER_TASK,
    CallAnswer,
    Grade,
    NumberAnswer,
    OptionAnswer,
    QuestionRecord,
    Reply,
    Task,
    build_knowledge_pool,
    build_math_pool,
    build_report,
    build_tool_use_pool,
    draw_questions,
    grade_replies,
)
from scripts.environments.spark_recovery.replay_table import draw_key, draw_number
from tests.common.repo import REPO_ROOT
from tests.cpu.environments.spark_recovery_sources import SPARK_RECOVERY, declared_flags, imported_modules

COMMAND = SPARK_RECOVERY / "evaluate_general_ability.py"
LOGIC = SPARK_RECOVERY / "general_ability.py"

# Rows 0, 1 and 2 of MMLU's all/test split.
MMLU_ROWS = [
    {
        "question": "Find the degree for the given field extension Q(sqrt(2), sqrt(3), sqrt(18)) over Q.",
        "subject": "abstract_algebra",
        "choices": ["0", "4", "2", "6"],
        "answer": 1,
    },
    {
        "question": "Let p = (1, 2, 5, 4)(2, 3) in S_5 . Find the index of <p> in S_5.",
        "subject": "abstract_algebra",
        "choices": ["8", "2", "24", "120"],
        "answer": 2,
    },
    {
        "question": "Find all zeros in the indicated finite field of the given polynomial with coefficients in that "
        "field. x^5 + 3x^3 + x^2 + 2x in Z_5",
        "subject": "abstract_algebra",
        "choices": ["0", "1", "0,1", "0,4"],
        "answer": 3,
    },
]
# Rows 0, 1113 and 819 of GSM8K's main/test split.
GSM8K_ROWS = [
    {
        "question": "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins "
        "for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh "
        "duck egg. How much in dollars does she make every day at the farmers' market?",
        "answer": "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\nShe makes 9 * 2 = $<<9*2=18>>18 every day at "
        "the farmer’s market.\n#### 18",
    },
    {
        "question": "The temperature was 2 degrees Celsius. It dropped 8 degrees Celsius overnight and then increased 3 "
        "degrees Celsius in the morning. What was the temperature, in degrees Celsius, in the morning?",
        "answer": "Start = +<<2=2>>2 degrees\nDrop 8 degrees = 2 - 8 = -6 degrees\nIncrease 3 degrees = -6 + 3 = -3 "
        "degrees\nIt was -3 degrees Celsius in the morning.\n#### -3",
    },
    {
        "question": "Twenty students are working together to raise money for a charity. Each earns the same amount. The "
        "charity raises a total of $175,000. $50,000 comes from organizations and the rest from the students. How much "
        "did each student raise?",
        "answer": "Amount raised by all students was 175,000-50,000 = <<175000-50000=125000>>125,000 dollars.\nAmount "
        "raised by each student was 125,000/20 = <<125000/20=6250>>6,250 dollars.\n#### 6,250",
    },
]
# Lines of BFCL_v3_simple.json and BFCL_v3_multiple.json, and of their ground truths under possible_answer/.
BFCL_QUESTION_LINES = [
    r"""{"id": "simple_0", "question": [[{"role": "user", "content": "Find the area of a triangle with a base of 10 units and height of 5 units."}]], "function": [{"name": "calculate_triangle_area", "description": "Calculate the area of a triangle given its base and height.", "parameters": {"type": "dict", "properties": {"base": {"type": "integer", "description": "The base of the triangle."}, "height": {"type": "integer", "description": "The height of the triangle."}, "unit": {"type": "string", "description": "The unit of measure (defaults to 'units' if not specified)"}}, "required": ["base", "height"]}}]}""",
    r"""{"id": "simple_1", "question": [[{"role": "user", "content": "Calculate the factorial of 5 using math functions."}]], "function": [{"name": "math.factorial", "description": "Calculate the factorial of a given number.", "parameters": {"type": "dict", "properties": {"number": {"type": "integer", "description": "The number for which factorial needs to be calculated."}}, "required": ["number"]}}]}""",
    r"""{"id": "simple_83", "question": [[{"role": "user", "content": "Calculate the distance between two GPS coordinates (33.4484 N, 112.0740 W) and (34.0522 N, 118.2437 W) in miles."}]], "function": [{"name": "calculate_distance", "description": "Calculate the distance between two GPS coordinates.", "parameters": {"type": "dict", "properties": {"coord1": {"type": "tuple", "description": "The first coordinate as (latitude, longitude).", "items": {"type": "float"}}, "coord2": {"type": "tuple", "description": "The second coordinate as (latitude, longitude).", "items": {"type": "float"}}, "unit": {"type": "string", "description": "The unit of distance. Options: 'miles', 'kilometers'."}}, "required": ["coord1", "coord2", "unit"]}}]}""",
    r"""{"id": "simple_94", "question": [[{"role": "user", "content": "Update my customer information with user id 43523 'name':'John Doe', 'email':'johndoe@email.com' in the database."}]], "function": [{"name": "update_user_info", "description": "Update user information in the database.", "parameters": {"type": "dict", "properties": {"user_id": {"type": "integer", "description": "The user ID of the customer."}, "update_info": {"type": "dict", "properties": {"name": {"type": "string", "description": "The customer's updated name."}, "email": {"type": "string", "description": "The customer's updated email."}}, "description": "The new information to update."}, "database": {"type": "string", "description": "The database where the user's information is stored.", "default": "CustomerInfo"}}, "required": ["user_id", "update_info"]}}]}""",
    r"""{"id": "simple_109", "question": [[{"role": "user", "content": "Generate a random forest model with 100 trees and a depth of 5 on the provided data my_data."}]], "function": [{"name": "random_forest.train", "description": "Train a Random Forest Model on given data", "parameters": {"type": "dict", "properties": {"n_estimators": {"type": "integer", "description": "The number of trees in the forest."}, "max_depth": {"type": "integer", "description": "The maximum depth of the tree."}, "data": {"type": "any", "description": "The training data for the model."}}, "required": ["n_estimators", "max_depth", "data"]}}]}""",
    r"""{"id": "simple_335", "question": [[{"role": "user", "content": "Find a Card of rank 'Queen' and suit 'Hearts' in the deck."}]], "function": [{"name": "find_card_in_deck", "description": "Locate a particular card in a deck based on rank and suit.", "parameters": {"type": "dict", "properties": {"rank": {"type": "string", "description": "Rank of the card (e.g. Ace, Two, King)."}, "suit": {"type": "string", "description": "Suit of the card (e.g. Hearts, Spades, Diamonds, Clubs)."}, "deck": {"type": "array", "items": {"type": "dict", "properties": {"rank": {"type": "string"}, "suit": {"type": "string"}}}, "description": "Deck of cards. If not provided, the deck will be a standard 52 card deck"}}, "required": ["rank", "suit"]}}]}""",
    r"""{"id": "simple_363", "question": [[{"role": "user", "content": "Find the closest sushi restaurant with a patio in Boston."}]], "function": [{"name": "restaurant_search.find_closest", "description": "Locate the closest sushi restaurant based on certain criteria, such as the presence of a patio.", "parameters": {"type": "dict", "properties": {"location": {"type": "string", "description": "The city, for instance Boston, MA"}, "cuisine": {"type": "string", "description": "Type of food like Sushi."}, "amenities": {"type": "array", "items": {"type": "string", "enum": ["Patio", "Wi-Fi", "Happy Hour", "Wheelchair Accessible"]}, "description": "Preferred amenities in the restaurant. Default 'Wi-Fi'."}}, "required": ["location", "cuisine"]}}]}""",
    r"""{"id": "multiple_0", "question": [[{"role": "user", "content": "Can I find the dimensions and properties of a triangle, if I know its three sides are 5 units, 4 units and 3 units long?"}]], "function": [{"name": "triangle_properties.get", "description": "Retrieve the dimensions, such as area and perimeter, of a triangle if lengths of three sides are given.", "parameters": {"type": "dict", "properties": {"side1": {"type": "integer", "description": "The length of first side of the triangle."}, "side2": {"type": "integer", "description": "The length of second side of the triangle."}, "side3": {"type": "integer", "description": "The length of third side of the triangle."}, "get_area": {"type": "boolean", "description": "A flag to determine whether to calculate the area of triangle. Default is true.", "default": true, "optional": true}, "get_perimeter": {"type": "boolean", "description": "A flag to determine whether to calculate the perimeter of triangle. Default is true.", "default": true, "optional": true}, "get_angles": {"type": "boolean", "description": "A flag to determine whether to calculate the internal angles of triangle. Default is true.", "default": true, "optional": true}}, "required": ["side1", "side2", "side3"]}}, {"name": "circle_properties.get", "description": "Retrieve the dimensions, such as area and circumference, of a circle if radius is given.", "parameters": {"type": "dict", "properties": {"radius": {"type": "float", "description": "The length of radius of the circle."}, "get_area": {"type": "boolean", "description": "A flag to determine whether to calculate the area of circle. Default is true.", "default": true, "optional": true}, "get_circumference": {"type": "boolean", "description": "A flag to determine whether to calculate the circumference of circle. Default is true.", "default": true, "optional": true}}, "required": ["radius"]}}]}""",
    r"""{"id": "multiple_199", "question": [[{"role": "user", "content": "Predict the growth of forest in Yellowstone for the next 5 years including human impact."}]], "function": [{"name": "forest_growth_forecast", "description": "Predicts the forest growth over the next N years based on current trends.", "parameters": {"type": "dict", "properties": {"location": {"type": "string", "description": "The location where you want to predict forest growth."}, "years": {"type": "integer", "description": "The number of years for the forecast."}, "include_human_impact": {"type": "boolean", "description": "Whether or not to include the impact of human activities in the forecast. If not provided, defaults to false."}}, "required": ["location", "years"]}}, {"name": "db_fetch_records", "description": "Fetch records from a specified database table based on certain conditions.", "parameters": {"type": "dict", "properties": {"database_name": {"type": "string", "description": "The name of the database."}, "table_name": {"type": "string", "description": "The name of the table from which records need to be fetched."}, "conditions": {"type": "dict", "properties": {"department": {"type": "string", "description": "The name of the department of students."}, "school": {"type": "string", "description": "The name of the school students are enrolled in."}}, "description": "The conditions based on which records are to be fetched."}, "fetch_limit": {"type": "integer", "description": "Limits the number of records to be fetched. If left empty, it fetches all records. (Optional) Default is 0."}}, "required": ["database_name", "table_name", "conditions"]}}]}""",
]
BFCL_ANSWER_LINES = [
    r"""{"id": "simple_0", "ground_truth": [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]}""",
    r"""{"id": "simple_1", "ground_truth": [{"math.factorial": {"number": [5]}}]}""",
    r"""{"id": "simple_83", "ground_truth": [{"calculate_distance": {"coord1": [[33.4484, -112.074]], "coord2": [[34.0522, -118.2437]], "unit": ["miles"]}}]}""",
    r"""{"id": "simple_94", "ground_truth": [{"update_user_info": {"user_id": [43523], "update_info": [{"name": ["John Doe"], "email": ["johndoe@email.com"]}], "database": ["CustomerInfo", ""]}}]}""",
    r"""{"id": "simple_109", "ground_truth": [{"random_forest.train": {"n_estimators": [100], "max_depth": [5], "data": ["my_data"]}}]}""",
    r"""{"id": "simple_335", "ground_truth": [{"find_card_in_deck": {"rank": ["Queen"], "suit": ["Hearts"], "deck": [""]}}]}""",
    r"""{"id": "simple_363", "ground_truth": [{"find_closest": {"location": ["Boston", "Boston, MA"], "cuisine": ["Sushi", "sushi"], "amenities": [["Patio"]]}}]}""",
    r"""{"id": "multiple_0", "ground_truth": [{"triangle_properties.get": {"side1": [5], "side2": [4], "side3": [3], "get_area": ["", true], "get_perimeter": ["", true], "get_angles": ["", true]}}]}""",
    r"""{"id": "multiple_199", "ground_truth": [{"forest_growth_forecast": {"location": ["Yellowstone", "yellowstone"], "years": [5], "include_human_impact": [true]}}]}""",
]
BFCL_QUESTIONS = [json.loads(line) for line in BFCL_QUESTION_LINES]
BFCL_ANSWERS = [json.loads(line) for line in BFCL_ANSWER_LINES]
# simple_94's acceptable values hold a dict; simple_363's ground truth names find_closest, which it does not offer.
POOLED_TOOL_USE = ["simple_0", "simple_1", "simple_83", "simple_109", "simple_335", "multiple_0", "multiple_199"]
TRIANGLE = "calculate_triangle_area"


def _request_characters(question) -> int:
    """What the pools bound: the characters of the message contents and of each tool as JSON."""
    contents = sum(len(message["content"]) for message in question.messages)
    return contents + sum(len(json.dumps(tool)) for tool in question.tools)


def _tool_use_answer(question_id: str) -> CallAnswer:
    pool = build_tool_use_pool(BFCL_QUESTIONS, BFCL_ANSWERS)
    return next(question.answer for question in pool if question.question_id == question_id)


def _schema_types(schema: dict, path: str = "") -> dict[str, str]:
    """The type at each place of ``schema``, through its properties and items."""
    types = {path or ".": schema["type"]}
    for name, value in schema.get("properties", {}).items():
        types |= _schema_types(value, f"{path}.{name}")
    if "items" in schema:
        types |= _schema_types(schema["items"], f"{path}[]")
    return types


def test_a_knowledge_question_lists_the_options_and_asks_for_the_letter_alone():
    pool = build_knowledge_pool(MMLU_ROWS)
    assert [(question.task, question.question_id) for question in pool] == [("knowledge", str(i)) for i in range(3)]
    assert pool[0].messages == [
        {
            "role": "user",
            "content": "Find the degree for the given field extension Q(sqrt(2), sqrt(3), sqrt(18)) over Q.\n\n"
            "A. 0\nB. 4\nC. 2\nD. 6\n\n"
            "Answer with the letter of the correct option and nothing else.",
        }
    ]
    assert pool[2].messages[0]["content"].split("\n\n")[1] == "A. 0\nB. 1\nC. 0,1\nD. 0,4"
    assert [question.answer for question in pool] == [OptionAnswer("B"), OptionAnswer("C"), OptionAnswer("D")]
    assert all(question.tools == [] for question in pool)
    with pytest.raises(ValueError, match="MMLU row 1 holds 3 options, not 4"):
        build_knowledge_pool([MMLU_ROWS[0], {**MMLU_ROWS[1], "choices": ["8", "2", "24"]}])


def test_a_math_question_asks_for_a_worked_answer_ending_on_an_answer_line():
    pool = build_math_pool(GSM8K_ROWS)
    assert [(question.task, question.question_id) for question in pool] == [("math", str(i)) for i in range(3)]
    assert pool[0].messages == [
        {
            "role": "user",
            "content": f"{GSM8K_ROWS[0]['question']}\n\n"
            'Work through the problem, then end your reply with a line of the form "Answer: <number>".',
        }
    ]
    assert [question.answer.value for question in pool] == [Decimal(18), Decimal(-3), Decimal(6250)]
    assert all(question.tools == [] for question in pool)
    with pytest.raises(ValueError, match="GSM8K row 0's answer holds no '####'"):
        build_math_pool([{**GSM8K_ROWS[0], "answer": "Janet makes $18 every day."}])


def test_a_tool_use_question_offers_each_function_as_an_openai_tool_in_json_schemas_types():
    pool = {question.question_id: question for question in build_tool_use_pool(BFCL_QUESTIONS, BFCL_ANSWERS)}
    assert pool["simple_83"].messages == BFCL_QUESTIONS[2]["question"][0]
    assert pool["simple_83"].tools == [
        {
            "type": "function",
            "function": {
                "name": "calculate_distance",
                "description": "Calculate the distance between two GPS coordinates.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "coord1": {
                            "type": "array",
                            "description": "The first coordinate as (latitude, longitude).",
                            "items": {"type": "number"},
                        },
                        "coord2": {
                            "type": "array",
                            "description": "The second coordinate as (latitude, longitude).",
                            "items": {"type": "number"},
                        },
                        "unit": {
                            "type": "string",
                            "description": "The unit of distance. Options: 'miles', 'kilometers'.",
                        },
                    },
                    "required": ["coord1", "coord2", "unit"],
                },
            },
        }
    ]
    functions = {
        question_id: [tool["function"] for tool in pool[question_id].tools]
        for question_id in ("simple_109", "simple_335", "multiple_0", "multiple_199")
    }
    assert _schema_types(functions["simple_109"][0]["parameters"]) == {
        ".": "object",
        ".n_estimators": "integer",
        ".max_depth": "integer",
        ".data": "string",
    }
    assert _schema_types(functions["simple_335"][0]["parameters"]) == {
        ".": "object",
        ".rank": "string",
        ".suit": "string",
        ".deck": "array",
        ".deck[]": "object",
        ".deck[].rank": "string",
        ".deck[].suit": "string",
    }
    assert [function["name"] for function in functions["multiple_0"]] == [
        "triangle_properties_get",
        "circle_properties_get",
    ]
    assert _schema_types(functions["multiple_0"][1]["parameters"])[".radius"] == "number"
    assert functions["multiple_0"][0]["parameters"]["properties"]["get_area"] == {
        "type": "boolean",
        "description": "A flag to determine whether to calculate the area of triangle. Default is true.",
        "default": True,
        "optional": True,
    }
    assert _schema_types(functions["multiple_199"][1]["parameters"]) == {
        ".": "object",
        ".database_name": "string",
        ".table_name": "string",
        ".conditions": "object",
        ".conditions.department": "string",
        ".conditions.school": "string",
        ".fetch_limit": "integer",
    }
    assert BFCL_QUESTIONS[2]["function"][0]["parameters"]["properties"]["coord1"]["type"] == "tuple", "rows unchanged"


def test_the_tool_use_pool_keeps_one_call_to_an_offered_function_with_no_dict_among_its_acceptable_values():
    pool = build_tool_use_pool(BFCL_QUESTIONS, BFCL_ANSWERS)
    assert [question.question_id for question in pool] == POOLED_TOOL_USE
    assert all(question.task == "tool_use" for question in pool)
    assert _tool_use_answer("simple_1") == CallAnswer("math_factorial", {"number": (5,)})
    two_calls = {**BFCL_ANSWERS[1], "ground_truth": BFCL_ANSWERS[1]["ground_truth"] * 2}
    listed_dict = {"id": "simple_1", "ground_truth": [{"math.factorial": {"number": [[{"value": [5]}]]}}]}
    for ground_truth in (two_calls, listed_dict):
        kept = build_tool_use_pool(BFCL_QUESTIONS, [ground_truth, *BFCL_ANSWERS[:1], *BFCL_ANSWERS[2:]])
        assert "simple_1" not in [question.question_id for question in kept]
    two_turns = {**BFCL_QUESTIONS[1], "question": BFCL_QUESTIONS[1]["question"] * 2}
    with pytest.raises(ValueError, match="BFCL question simple_1 holds 2 turns, not one"):
        build_tool_use_pool([two_turns], BFCL_ANSWERS)
    with pytest.raises(KeyError, match="simple_1"):
        build_tool_use_pool(BFCL_QUESTIONS[:2], BFCL_ANSWERS[:1])


def test_each_pool_leaves_out_a_request_past_the_character_bound():
    """A request exactly at the bound stays; one character more is left out. The characters are those of the message
    contents and of each tool as JSON."""
    padded = {
        "knowledge": lambda extra: build_knowledge_pool(
            [{**MMLU_ROWS[0], "question": MMLU_ROWS[0]["question"] + extra}]
        ),
        "math": lambda extra: build_math_pool([{**GSM8K_ROWS[0], "question": GSM8K_ROWS[0]["question"] + extra}]),
        "tool_use": lambda extra: build_tool_use_pool(
            [{**BFCL_QUESTIONS[0], "question": [[{"role": "user", "content": "Find the area." + extra}]]}],
            BFCL_ANSWERS[:1],
        ),
    }
    for task, build in padded.items():
        (question,) = build("")
        room = MAX_REQUEST_CHARACTERS - _request_characters(question)
        assert room > 0, task
        (at_bound,) = build("x" * room)
        assert _request_characters(at_bound) == MAX_REQUEST_CHARACTERS, task
        assert build("x" * (room + 1)) == [], task


@pytest.mark.parametrize(
    ("text", "correct", "followed_format"),
    [
        ("B", True, True),
        (" B\n", True, True),
        ("C", False, True),
        ('{"answer": "B"}', True, False),
        ("The answer is B.", True, False),
        ("Answer: B", True, False),
        ("B. 4", True, False),
        ("A good guess is B.", False, False),
        ("AB", False, False),
        ("b", False, False),
        ("", False, False),
    ],
)
def test_a_knowledge_reply_is_graded_on_its_first_standalone_letter_and_kept_format_as_one_letter_alone(
    text, correct, followed_format
):
    assert OptionAnswer("B").grade(Reply(text)) == Grade(correct, followed_format)


@pytest.mark.parametrize(
    ("value", "text", "correct", "followed_format"),
    [
        (18, "Janet sells 16 - 3 - 4 = 9 eggs.\nShe makes 9 * 2 = $18.\n\nAnswer: 18\n", True, True),
        (18, "Answer: $18", True, True),
        (18, "Answer: 18.00", True, True),
        (18, "Answer: 17", False, True),
        (18, "She makes $18 every day at the farmers' market.", True, False),
        (18, "Answer: 18 dollars", True, False),
        (18, "**Answer: 18**", True, False),
        (18, "She makes 9 * 2 = 18. Answer:18", True, False),
        (18, "Answer: 18\nThat is 9 eggs at $2 each.", False, False),
        (18, "", False, False),
        (6250, "Answer: 6,250", True, True),
        (6250, "Answer: $6,250.00", True, True),
        (6250, "Answer: 6.250", False, True),
        (-3, "Answer: -3", True, True),
        (-3, "It was 3 degrees below zero.\nAnswer: 3", False, True),
    ],
)
def test_a_math_reply_is_graded_on_its_last_number_and_kept_format_as_a_final_answer_line(
    value, text, correct, followed_format
):
    assert NumberAnswer(Decimal(value)).grade(Reply(text)) == Grade(correct, followed_format)


@pytest.mark.parametrize(
    ("question_id", "tool_calls", "correct", "followed_format"),
    [
        ("simple_0", [(TRIANGLE, '{"base": 10, "height": 5}')], True, True),
        ("simple_0", [(TRIANGLE, '{"base": 10, "height": 5, "unit": "units"}')], True, True),
        ("simple_0", [(TRIANGLE, '{"base": 10.0, "height": 5, "unit": "Units"}')], True, True),
        ("simple_0", [(TRIANGLE, '{"base": 10, "height": 5, "unit": "cm"}')], False, True),
        ("simple_0", [(TRIANGLE, '{"base": "10", "height": 5}')], False, True),
        ("simple_0", [(TRIANGLE, '{"base": true, "height": 5}')], False, True),
        ("simple_0", [(TRIANGLE, '{"base": 10}')], False, True),
        ("simple_0", [(TRIANGLE, '{"base": 10, "height": 5, "color": "red"}')], False, True),
        ("simple_0", [("calculate_area", '{"base": 10, "height": 5}')], False, True),
        ("simple_0", [(TRIANGLE, '{"base": 10, "height": 5}')] * 2, False, False),
        ("simple_0", [], False, False),
        ("simple_0", [(TRIANGLE, '{"base": 10, "height": 5')], False, False),
        ("simple_0", [(TRIANGLE, "[10, 5]")], False, False),
        ("simple_0", [(TRIANGLE, '"{\\"base\\": 10, \\"height\\": 5}"')], False, False),
        ("simple_1", [("math_factorial", '{"number": 5}')], True, True),
        ("simple_1", [("math.factorial", '{"number": 5}')], False, True),
        ("multiple_0", [("triangle_properties_get", '{"side1": 5, "side2": 4, "side3": 3}')], True, True),
        (
            "multiple_0",
            [("triangle_properties_get", '{"side1": 5, "side2": 4, "side3": 3, "get_area": true}')],
            True,
            True,
        ),
        (
            "multiple_0",
            [("triangle_properties_get", '{"side1": 5, "side2": 4, "side3": 3, "get_area": 1}')],
            False,
            True,
        ),
        (
            "multiple_0",
            [("triangle_properties_get", '{"side1": 5, "side2": 4, "side3": 3, "get_area": false}')],
            False,
            True,
        ),
        ("multiple_0", [("circle_properties_get", '{"radius": 5}')], False, True),
        ("multiple_199", [("forest_growth_forecast", '{"location": "Yellowstone", "years": 5}')], False, True),
        (
            "multiple_199",
            [("forest_growth_forecast", '{"location": "yellow-stone", "years": 5, "include_human_impact": true}')],
            True,
            True,
        ),
        (
            "simple_83",
            [
                (
                    "calculate_distance",
                    '{"coord1": [33.4484, -112.0740], "coord2": [34.0522, -118.2437], "unit": "Miles"}',
                )
            ],
            True,
            True,
        ),
        (
            "simple_83",
            [
                (
                    "calculate_distance",
                    '{"coord1": [-112.074, 33.4484], "coord2": [34.0522, -118.2437], "unit": "miles"}',
                )
            ],
            False,
            True,
        ),
        (
            "simple_83",
            [("calculate_distance", '{"coord1": [33.4484], "coord2": [34.0522, -118.2437], "unit": "miles"}')],
            False,
            True,
        ),
    ],
)
def test_a_tool_use_reply_is_graded_on_its_one_call_and_kept_format_as_one_call_of_json_object_arguments(
    question_id, tool_calls, correct, followed_format
):
    reply = Reply("", tuple(tool_calls))
    assert _tool_use_answer(question_id).grade(reply) == Grade(correct, followed_format)


@pytest.mark.parametrize(
    ("given", "accepted", "equal"),
    [
        ("boston ma", "Boston, MA", True),
        ("BOSTON-MA.", "Boston, MA", True),
        ("new_york*city^", "New York City", True),
        ('it"s', "it's", True),
        ("Boston!", "Boston", False),
        (["santa barbara", "MONTEREY"], ["Santa Barbara", "Monterey"], True),
        (["Monterey", "Santa Barbara"], ["Santa Barbara", "Monterey"], False),
        ([[1, 2.0]], [[1.0, 2]], True),
        ([True], [1], False),
        (0, False, False),
        (None, "", False),
    ],
)
def test_an_argument_value_matches_by_bfcls_rules(given, accepted, equal):
    """Strings once BFCL standardizes both, numbers numerically but never against a bool, lists element by element."""
    answer = CallAnswer("f", {"x": (accepted,)})
    assert answer.grade(Reply("", (("f", json.dumps({"x": given})),))) == Grade(equal, followed_format=True)


def _large_pools(seed_rows: int) -> dict[Task, list]:
    """Pools of ``seed_rows`` questions per task, each a fixture row under a new index or id."""
    questions = [{**BFCL_QUESTIONS[0], "id": f"simple_{index}"} for index in range(seed_rows)]
    answers = [{**BFCL_ANSWERS[0], "id": f"simple_{index}"} for index in range(seed_rows)]
    return {
        "knowledge": build_knowledge_pool([MMLU_ROWS[index % 3] for index in range(seed_rows)]),
        "math": build_math_pool([GSM8K_ROWS[index % 3] for index in range(seed_rows)]),
        "tool_use": build_tool_use_pool(questions, answers),
    }


def test_every_task_has_a_draw_size():
    assert set(QUESTIONS_PER_TASK) == set(get_args(Task))
    assert QUESTIONS_PER_TASK == {"knowledge": 500, "math": 300, "tool_use": 300}


def test_a_draw_takes_each_tasks_questions_first_in_the_order_of_the_seeded_draw_numbers_of_their_ids():
    pools = _large_pools(600)
    drawn = draw_questions(pools, seed=4)
    assert [question.task for question in drawn] == [
        task for task in get_args(Task) for _ in range(QUESTIONS_PER_TASK[task])
    ]
    for task in get_args(Task):
        ids = [question.question_id for question in drawn if question.task == task]
        assert len(set(ids)) == len(ids) == QUESTIONS_PER_TASK[task], f"{task}: no question twice"
        ordered = sorted(pools[task], key=lambda question: draw_number(draw_key(4, task, question.question_id)))
        assert ids == [question.question_id for question in ordered[: QUESTIONS_PER_TASK[task]]]
    assert draw_questions(pools, seed=4) == drawn, "one seed, one draw"
    other = draw_questions(pools, seed=5)
    for task in get_args(Task):
        assert {q.question_id for q in other if q.task == task} != {q.question_id for q in drawn if q.task == task}


def test_a_cap_draws_fewer_questions_of_each_task_and_never_more_than_its_size():
    pools = _large_pools(600)
    capped = draw_questions(pools, seed=4, cap=7)
    for task in get_args(Task):
        ids = [question.question_id for question in capped if question.task == task]
        full = [question.question_id for question in draw_questions(pools, seed=4) if question.task == task]
        assert ids == full[:7], f"{task}: a capped draw is the start of the full one"
    assert draw_questions(pools, seed=4, cap=10_000) == draw_questions(pools, seed=4)
    with pytest.raises(ValueError, match="a draw takes at least one question per task, not 0"):
        draw_questions(pools, seed=4, cap=0)
    with pytest.raises(ValueError, match="the math pool holds 3 questions, and a draw takes 300"):
        draw_questions({**pools, "math": build_math_pool(GSM8K_ROWS)}, seed=4)


def _graded_records() -> list[QuestionRecord]:
    knowledge, math, tool_use = (
        build_knowledge_pool(MMLU_ROWS),
        build_math_pool(GSM8K_ROWS[:2]),
        build_tool_use_pool(BFCL_QUESTIONS, BFCL_ANSWERS)[:2],
    )
    replies = [
        Reply("B"),
        Reply("The answer is C."),
        Reply("A"),
        Reply("She makes $18.\nAnswer: 18"),
        Reply("It was 3 degrees below zero."),
        Reply("", ((TRIANGLE, '{"base": 10, "height": 5}'),)),
        Reply("I would call math.factorial(5)."),
    ]
    return grade_replies([*knowledge, *math, *tool_use], replies)


def test_replies_are_graded_into_records_in_question_order():
    records = _graded_records()
    assert [(record.task, record.question_id, record.correct, record.followed_format) for record in records] == [
        ("knowledge", "0", True, True),
        ("knowledge", "1", True, False),
        ("knowledge", "2", False, True),
        ("math", "0", True, True),
        ("math", "1", False, False),
        ("tool_use", "simple_0", True, True),
        ("tool_use", "simple_1", False, False),
    ]
    assert records[5].tool_calls == ((TRIANGLE, '{"base": 10, "height": 5}'),)
    assert records[6].reply == "I would call math.factorial(5)." and records[6].tool_calls == ()
    with pytest.raises(ValueError, match="zip"):
        grade_replies(build_knowledge_pool(MMLU_ROWS), [Reply("B")])


def test_the_report_counts_each_tasks_questions_correct_answers_and_kept_formats():
    report = build_report("served-model", 3, _graded_records())
    assert report == {
        "model": "served-model",
        "seed": 3,
        "sampling": {"temperature": 0.0, "max_tokens": MAX_ANSWER_TOKENS},
        "tasks": {
            "knowledge": {"questions": 3, "correct": 2, "accuracy": 2 / 3, "followed_format": 2},
            "math": {"questions": 2, "correct": 1, "accuracy": 0.5, "followed_format": 1},
            "tool_use": {"questions": 2, "correct": 1, "accuracy": 0.5, "followed_format": 1},
        },
    }
    assert json.loads(json.dumps(report)) == report
    with pytest.raises(ValueError, match="no tool_use record to report"):
        build_report("served-model", 3, [record for record in _graded_records() if record.task != "tool_use"])


def test_records_are_saved_as_json_lines_to_a_new_file(tmp_path):
    records = _graded_records()
    path = tmp_path / "check" / "records.jsonl"
    save_records(records, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(records)
    assert json.loads(lines[1]) == {
        "task": "knowledge",
        "question_id": "1",
        "reply": "The answer is C.",
        "tool_calls": [],
        "correct": True,
        "followed_format": False,
    }
    assert json.loads(lines[5]) == {
        "task": "tool_use",
        "question_id": "simple_0",
        "reply": "",
        "tool_calls": [[TRIANGLE, '{"base": 10, "height": 5}']],
        "correct": True,
        "followed_format": True,
    }
    with pytest.raises(FileExistsError):
        save_records(records, path)
    assert path.read_text(encoding="utf-8").splitlines() == lines, "the first file stands"


def test_the_command_declares_every_flag_its_usage_names():
    usage = ast.get_docstring(ast.parse(COMMAND.read_text(encoding="utf-8"))).partition("Usage:")[2]
    named = set(re.findall(r"--\w+", usage))
    assert named == {"--model", "--seed", "--questions", "--base_url", "--output_path", "--max_workers"}
    assert declared_flags(COMMAND) == {"--seed", "--questions", "--output_path", "--max_workers"}
    assert named <= declared_flags(COMMAND) | declared_flags(REPO_ROOT / "scripts" / "cli_arguments.py")


def test_the_command_downloads_each_dataset_at_its_pinned_revision_with_no_token():
    downloads = [
        node
        for node in ast.walk(ast.parse(COMMAND.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"load_dataset", "hf_hub_download"}
    ]
    revisions = [keyword.value.id for node in downloads for keyword in node.keywords if keyword.arg == "revision"]
    assert sorted(revisions) == ["BFCL_REVISION", "GSM8K_REVISION", "MMLU_REVISION"]
    assert not [
        keyword.arg for node in downloads for keyword in node.keywords if keyword.arg in {"token", "trust_remote_code"}
    ]
    for revision in (MMLU_REVISION, GSM8K_REVISION, BFCL_REVISION):
        assert re.fullmatch("[0-9a-f]{40}", revision), "a pin is a full commit hash"


def test_the_checks_logic_imports_the_standard_library_and_its_own_package_alone():
    """So the check's logic runs where neither datasets nor an OpenAI client is installed."""
    foreign = sorted(
        module
        for module in imported_modules(LOGIC)
        if module.split(".")[0] not in sys.stdlib_module_names
        and not module.startswith("scripts.environments.spark_recovery.")
    )
    assert not foreign, foreign


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
