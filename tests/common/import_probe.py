"""The modules beyond the standard library that importing a module loads, read in a fresh interpreter."""

import textwrap
from collections.abc import Sequence

from tests.common.repo import probe_findings

_MARKER = "PROBE_IMPORTS:"


def probe_imports(module: str, *, stand_ins: Sequence[str] = ()) -> list[str]:
    """The modules beyond the standard library that importing ``module`` loads, in a fresh interpreter at the repo
    root, with each of ``stand_ins`` bound to a mock first and left out."""
    script = textwrap.dedent(
        f"""
        import sys
        from unittest import mock

        before = set(sys.modules)
        stand_ins = {list(stand_ins)!r}
        for name in stand_ins:
            sys.modules[name] = mock.MagicMock()
        import {module}
        loaded = set(sys.modules) - before - set(stand_ins)
        beyond = sorted(name for name in loaded if name.partition(".")[0] not in sys.stdlib_module_names)
        print({_MARKER!r} + "|".join(beyond))
        """
    )
    return probe_findings(script, _MARKER)
