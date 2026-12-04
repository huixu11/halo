"""What a Spark recovery module imports, read from its source without importing it."""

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
