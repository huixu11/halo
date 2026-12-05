"""What a Spark recovery module imports and which flags it declares and requires, read from its source without
importing it."""

import ast
from pathlib import Path

from tests.common.repo import REPO_ROOT

SPARK_RECOVERY = REPO_ROOT / "scripts" / "environments" / "spark_recovery"


def imported_modules(path: Path) -> set[str]:
    """Every module ``path`` imports, and every name it imports from a module as ``module.name``."""
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.update({node.module, *(f"{node.module}.{alias.name}" for alias in node.names)})
    return modules


def _add_argument_calls(path: Path) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
    ]


def _literal_flags(call: ast.Call) -> set[str]:
    """The flags an ``add_argument`` call names by string literals, its aliases included."""
    return {
        argument.value
        for argument in call.args
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str) and argument.value.startswith("-")
    }


def declared_flags(path: Path) -> set[str]:
    """Every flag ``path`` names by a string literal in an ``add_argument`` call, its aliases included."""
    return {flag for call in _add_argument_calls(path) for flag in _literal_flags(call)}


def required_flags(path: Path) -> set[str]:
    """The flags of :func:`declared_flags` whose ``add_argument`` call passes ``required=True``."""
    return {
        flag
        for call in _add_argument_calls(path)
        if any(
            keyword.arg == "required" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
            for keyword in call.keywords
        )
        for flag in _literal_flags(call)
    }
