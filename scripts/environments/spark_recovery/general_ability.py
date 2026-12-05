"""The general-ability check apart from any model client: questions from three public datasets, each pinned to one
commit (MMLU for knowledge, GSM8K for math, the Berkeley Function Calling Leaderboard's simple and multiple categories
for tool use), a seeded draw of each task's pool, each reply graded on whether it is correct and whether it kept the
format its question asks for, and the report of one model's graded draw."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, get_args

from scripts.environments.spark_recovery.evaluation import MAX_ANSWER_TOKENS, TEMPERATURE, Messages
from scripts.environments.spark_recovery.replay_table import draw_key, draw_number

# The datasets at the commits their questions are read at: a question's id, a row index or BFCL's own id, names the
# same question for as long as the pins hold.
MMLU_DATASET = "cais/mmlu"
MMLU_CONFIG = "all"
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
GSM8K_DATASET = "openai/gsm8k"
GSM8K_CONFIG = "main"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
TEST_SPLIT = "test"
BFCL_DATASET = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
# Each category's questions and its ground truths, one JSON object per line.
BFCL_FILES = (
    ("BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"),
    ("BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json"),
)
# The most characters a request's message contents and tools, as JSON, may hold, so its prompt fits the 1,536 tokens
# the server's 2,048-token context leaves beside the answer budget: the longest request it keeps takes 878 tokens
# through the model's chat template, and one of 4,000 characters at the densest long request's rate would take
# about 1,210.
MAX_REQUEST_CHARACTERS = 4000
OPTION_LETTERS = "ABCD"
KNOWLEDGE_TEMPLATE = "{question}\n\n{options}\n\nAnswer with the letter of the correct option and nothing else."
MATH_TEMPLATE = (
    '{question}\n\nWork through the problem, then end your reply with a line of the form "Answer: <number>".'
)
# BFCL's name for each parameter type its Python categories use, and the JSON Schema type it stands for.
_JSON_SCHEMA_TYPES = {
    "string": "string",
    "integer": "integer",
    "float": "number",
    "boolean": "boolean",
    "array": "array",
    "tuple": "array",
    "dict": "object",
    "any": "string",
}
_OPTION = f"[{OPTION_LETTERS}]"
# An option letter with no letter on either side; [^\W\d_] is any letter.
_STANDALONE_OPTION = re.compile(rf"(?<![^\W\d_]){_OPTION}(?![^\W\d_])")
# A number as a reply writes it: an optional minus, digits with optional thousands commas, an optional decimal part.
_NUMBER = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
_ANY_NUMBER = re.compile(_NUMBER)
_ANSWER_LINE = re.compile(rf"Answer: \$?{_NUMBER}")
# What BFCL's standardize_string drops from a string before it lowercases it and turns ' into ".
_STRING_NOISE = re.compile(r"[ ,./\-_*^]")

Task = Literal["knowledge", "math", "tool_use"]
# Questions drawn per task unless a caller caps them: near 80% accuracy, a standard error of about two points.
QUESTIONS_PER_TASK: Mapping[Task, int] = {"knowledge": 500, "math": 300, "tool_use": 300}


@dataclass(frozen=True)
class Reply:
    """A model's reply to one question: its text, empty when it holds none, and the tool calls the server parsed out
    of it as (name, arguments as a JSON string) pairs."""

    text: str
    tool_calls: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Grade:
    """Whether a reply answers its question correctly, and whether it kept the format the question asks for."""

    correct: bool
    followed_format: bool


@dataclass(frozen=True)
class OptionAnswer:
    """The letter of a multiple-choice question's correct option."""

    letter: str

    def grade(self, reply: Reply) -> Grade:
        """Correct when the reply's first standalone capital A to D, one with no letter on either side, is the letter;
        in format when the reply, stripped, is one letter A to D and nothing else."""
        first = _STANDALONE_OPTION.search(reply.text)
        followed_format = re.fullmatch(_OPTION, reply.text.strip()) is not None
        return Grade(first is not None and first.group() == self.letter, followed_format)


@dataclass(frozen=True)
class NumberAnswer:
    """The number a math question's reply ends on."""

    value: Decimal

    def grade(self, reply: Reply) -> Grade:
        """Correct when the last number anywhere in the reply, its thousands commas dropped, equals the value; in
        format when the reply's last non-empty line is ``Answer: `` and one number, a ``$`` allowed before it."""
        numbers = _ANY_NUMBER.findall(reply.text)
        lines = [line.strip() for line in reply.text.splitlines() if line.strip()]
        correct = bool(numbers) and Decimal(numbers[-1].replace(",", "")) == self.value
        return Grade(correct, bool(lines) and _ANSWER_LINE.fullmatch(lines[-1]) is not None)


def _standardize(text: str) -> str:
    """``text`` as BFCL's standardize_string compares it."""
    return _STRING_NOISE.sub("", text).lower().replace("'", '"')


def _matches(given: object, accepted: object) -> bool:
    """Whether an argument's value ``given`` equals the acceptable value ``accepted``: numbers numerically, a bool
    only an equal bool, strings once BFCL standardizes both, and lists element by element by the same rule."""
    if isinstance(given, bool) or isinstance(accepted, bool):
        return type(given) is type(accepted) and given == accepted
    if isinstance(accepted, str):
        return isinstance(given, str) and _standardize(given) == _standardize(accepted)
    if isinstance(accepted, list):
        return isinstance(given, list) and len(given) == len(accepted) and all(map(_matches, given, accepted))
    return given == accepted


@dataclass(frozen=True)
class CallAnswer:
    """The one function call a tool-use question's reply makes: the function's ``name`` as its tool offers it, and the
    acceptable values of each argument, where an empty string means the call may leave the argument out."""

    name: str
    arguments: Mapping[str, tuple[object, ...]]

    def grade(self, reply: Reply) -> Grade:
        """In format when the reply makes exactly one tool call, whose arguments parse as a JSON object; correct when,
        besides, the call names the function, passes no argument the answer does not list, and passes each argument
        it lists with one of its acceptable values, or leaves it out where an empty string is acceptable."""
        if len(reply.tool_calls) != 1:
            return Grade(correct=False, followed_format=False)
        name, text = reply.tool_calls[0]
        try:
            arguments = json.loads(text)
        except json.JSONDecodeError:
            return Grade(correct=False, followed_format=False)
        if not isinstance(arguments, dict):
            return Grade(correct=False, followed_format=False)
        correct = (
            name == self.name
            and arguments.keys() <= self.arguments.keys()
            and all(
                any(_matches(arguments[argument], value) for value in accepted)
                if argument in arguments
                else "" in accepted
                for argument, accepted in self.arguments.items()
            )
        )
        return Grade(correct, followed_format=True)


@dataclass(frozen=True)
class Question:
    """Question ``question_id`` of ``task``: the ``messages`` and the ``tools`` its request carries, no tools outside
    tool use, and the ``answer`` its reply is graded against."""

    task: Task
    question_id: str
    messages: Messages
    tools: list[dict[str, object]]
    answer: OptionAnswer | NumberAnswer | CallAnswer


@dataclass(frozen=True)
class QuestionRecord:
    """The reply a model gave one question, its text and its tool calls, and its grade."""

    task: Task
    question_id: str
    reply: str
    tool_calls: tuple[tuple[str, str], ...]
    correct: bool
    followed_format: bool


def _fitting(questions: Iterable[Question]) -> list[Question]:
    """``questions`` but those whose message contents and tools, as JSON, run past :data:`MAX_REQUEST_CHARACTERS`."""
    return [
        question
        for question in questions
        if sum(len(message["content"]) for message in question.messages)
        + sum(len(json.dumps(tool)) for tool in question.tools)
        <= MAX_REQUEST_CHARACTERS
    ]


def build_knowledge_pool(rows: Iterable[Mapping[str, object]]) -> list[Question]:
    """The knowledge questions of MMLU's rows, each row's index its id, but those whose request would not fit the
    server. One user message asks for the letter of the correct option alone. Raises on a row without four options."""
    questions = []
    for index, row in enumerate(rows):
        if len(row["choices"]) != len(OPTION_LETTERS):
            raise ValueError(f"MMLU row {index} holds {len(row['choices'])} options, not {len(OPTION_LETTERS)}")
        options = "\n".join(
            f"{letter}. {choice}" for letter, choice in zip(OPTION_LETTERS, row["choices"], strict=True)
        )
        prompt = KNOWLEDGE_TEMPLATE.format(question=row["question"], options=options)
        answer = OptionAnswer(OPTION_LETTERS[row["answer"]])
        questions.append(Question("knowledge", str(index), [{"role": "user", "content": prompt}], [], answer))
    return _fitting(questions)


def build_math_pool(rows: Iterable[Mapping[str, object]]) -> list[Question]:
    """The math questions of GSM8K's rows, each row's index its id and the number after the ``####`` of its answer
    the reference, but those whose request would not fit the server. One user message asks for a worked answer ending
    on an ``Answer:`` line. Raises on an answer holding no ``####``."""
    questions = []
    for index, row in enumerate(rows):
        _, marker, reference = row["answer"].rpartition("####")
        if not marker:
            raise ValueError(f"GSM8K row {index}'s answer holds no '####' before its final number")
        prompt = MATH_TEMPLATE.format(question=row["question"])
        answer = NumberAnswer(Decimal(reference.strip().replace(",", "")))
        questions.append(Question("math", str(index), [{"role": "user", "content": prompt}], [], answer))
    return _fitting(questions)


def _json_schema(schema: Mapping[str, object]) -> dict[str, object]:
    """``schema`` with each of BFCL's type names turned into JSON Schema's, through its properties and items."""
    converted = {**schema, "type": _JSON_SCHEMA_TYPES[schema["type"]]}
    if "properties" in schema:
        converted["properties"] = {name: _json_schema(value) for name, value in schema["properties"].items()}
    if "items" in schema:
        converted["items"] = _json_schema(schema["items"])
    return converted


def _holds_dict(value: object) -> bool:
    return isinstance(value, dict) or (isinstance(value, list) and any(map(_holds_dict, value)))


def build_tool_use_pool(
    question_rows: Iterable[Mapping[str, object]], answer_rows: Iterable[Mapping[str, object]]
) -> list[Question]:
    """The tool-use questions of BFCL's rows, each id the dataset's own, paired with the ground truth of that id. The
    request carries the question's one turn and each function as an OpenAI tool, its parameter types in JSON Schema's
    names and each ``.`` of its name a ``_``, as in the answer's name. A question is left out when its ground truth is
    not one call to one of its functions, when an acceptable value holds a dict, which the grading reads no nesting of,
    or when its request would not fit the server. Raises on a question of more than one turn or with no ground truth."""
    ground_truths = {row["id"]: row["ground_truth"] for row in answer_rows}
    questions = []
    for row in question_rows:
        if len(row["question"]) != 1:
            raise ValueError(f"BFCL question {row['id']} holds {len(row['question'])} turns, not one")
        calls = ground_truths[row["id"]]
        if len(calls) != 1:
            continue
        ((name, arguments),) = calls[0].items()
        offered = [function["name"] for function in row["function"]]
        if name not in offered or any(_holds_dict(value) for values in arguments.values() for value in values):
            continue
        tools = [
            {
                "type": "function",
                "function": {
                    "name": function["name"].replace(".", "_"),
                    "description": function["description"],
                    "parameters": _json_schema(function["parameters"]),
                },
            }
            for function in row["function"]
        ]
        answer = CallAnswer(name.replace(".", "_"), {key: tuple(values) for key, values in arguments.items()})
        messages = [dict(message) for message in row["question"][0]]
        questions.append(Question("tool_use", row["id"], messages, tools, answer))
    return _fitting(questions)


def draw_questions(pools: Mapping[Task, Sequence[Question]], seed: int, cap: int | None = None) -> list[Question]:
    """``seed``'s draw from each task's pool, in task order: the task's :data:`QUESTIONS_PER_TASK` questions, or
    ``cap`` where that is fewer, first in the order of :func:`draw_number` of the draw key of ``seed``, the task and
    the question id, the same in every process. Raises on a cap below one and on a pool smaller than its draw."""
    if cap is not None and cap < 1:
        raise ValueError(f"a draw takes at least one question per task, not {cap}")
    drawn = []
    for task in get_args(Task):
        count = QUESTIONS_PER_TASK[task] if cap is None else min(cap, QUESTIONS_PER_TASK[task])
        if count > len(pools[task]):
            raise ValueError(f"the {task} pool holds {len(pools[task])} questions, and a draw takes {count}")
        drawn += sorted(pools[task], key=lambda question: draw_number(draw_key(seed, task, question.question_id)))[
            :count
        ]
    return drawn


def grade_replies(questions: Sequence[Question], replies: Sequence[Reply]) -> list[QuestionRecord]:
    """The record of each question's reply, ``replies`` holding one per question, in order. Raises on a count of
    replies other than the count of questions."""
    records = []
    for question, reply in zip(questions, replies, strict=True):
        grade = question.answer.grade(reply)
        records.append(
            QuestionRecord(
                question.task, question.question_id, reply.text, reply.tool_calls, grade.correct, grade.followed_format
            )
        )
    return records


def build_report(model: str, seed: int, records: Sequence[QuestionRecord]) -> dict[str, object]:
    """The JSON object the check prints: the model, the seed, the sampling settings and, per task in task order, the
    question count, the correct answers and their fraction, and the replies that kept the format. Raises on a task
    with no record."""
    tasks = {}
    for task in get_args(Task):
        graded = [record for record in records if record.task == task]
        if not graded:
            raise ValueError(f"no {task} record to report")
        correct = sum(record.correct for record in graded)
        tasks[task] = {
            "questions": len(graded),
            "correct": correct,
            "accuracy": correct / len(graded),
            "followed_format": sum(record.followed_format for record in graded),
        }
    return {
        "model": model,
        "seed": seed,
        "sampling": {"temperature": TEMPERATURE, "max_tokens": MAX_ANSWER_TOKENS},
        "tasks": tasks,
    }
