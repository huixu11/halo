#!/usr/bin/env python
"""The SparkPilot Modal launcher loads where ``modal run`` runs it, on a machine with Modal and no torch: importing it
loads no module beyond the standard library and its own package's, so never Halo, and of its package it alone
imports Modal. The import runs out of process under a stand-in for Modal, so no test imports Modal itself."""

import ast
import textwrap

import pytest

from tests.common.repo import REPO_ROOT, probe_findings

PACKAGE = "scripts.environments.sparkpilot"
LAUNCHER = f"{PACKAGE}.modal_episodes"
LOADED_MARKER = "LAUNCHER_LOADED:"
# The modules importing the launcher adds beyond the standard library, with a stand-in bound to `modal` first.
PROBE = textwrap.dedent(
    f"""
    import sys
    from unittest import mock

    before = set(sys.modules)
    sys.modules["modal"] = mock.MagicMock()
    import {LAUNCHER}
    loaded = set(sys.modules) - before - {{"modal"}}
    beyond = sorted(name for name in loaded if name.partition(".")[0] not in sys.stdlib_module_names)
    print({LOADED_MARKER!r} + "|".join(beyond))
    """
)


def _imports_modal(path) -> bool:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import) and any(alias.name.partition(".")[0] == "modal" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").partition(".")[0] == "modal":
            return True
    return False


def test_importing_the_launcher_loads_its_own_package_beside_the_standard_library_and_never_halo():
    loaded = probe_findings(PROBE, LOADED_MARKER)
    assert {LAUNCHER, f"{PACKAGE}.episode_run", f"{PACKAGE}.repository"} <= set(loaded), loaded
    foreign = [name for name in loaded if name != "scripts" and not name.startswith("scripts.")]
    assert not foreign, (
        f"importing {LAUNCHER} loads {foreign}: `modal run` imports it on a machine with Modal and no torch, so it "
        "and the modules it imports reach only the standard library and Modal; build what needs Halo into the "
        "command the container runs instead"
    )


def test_of_its_package_the_launcher_alone_imports_modal():
    """The CPU tests import the package's other modules, and no test imports Modal."""
    importers = sorted(
        path.name for path in REPO_ROOT.joinpath(*PACKAGE.split(".")).glob("*.py") if _imports_modal(path)
    )
    assert importers == [f"{LAUNCHER.rpartition('.')[2]}.py"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
