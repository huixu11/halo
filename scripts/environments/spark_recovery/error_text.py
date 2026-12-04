"""The error summary a prompt shows of a failed run: its exception's message line and deepest cause, scrubbed of
what one run of a job names and the next does not (application and executor ids, hosts, ports, times, paths) and
cut to a fixed length."""

from __future__ import annotations

import re

ERROR_SUMMARY_MAX_CHARS = 400
_CAUSE_PREFIX = "Caused by: "
_SCRUBS = (
    # Paths first, so an id or a time inside one goes with it.
    (re.compile(r"(?<![\w.])(?:[A-Za-z]:\\|/)(?:[\w.@+-]+[\\/])+[\w.@+-]*(?::\d+)?"), "<path>"),
    (re.compile(r"\bapp-\d{14}-\d{4}\b|\bapplication_\d+_\d+\b|\blocal-\d{13}\b"), "<app-id>"),
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE), "<uuid>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"), "<time>"),
    # Epoch milliseconds, as Spark stamps its events.
    (re.compile(r"\b\d{13}\b"), "<time>"),
    (re.compile(r"\bBlockManagerId\([^)]*\)"), "BlockManagerId(<id>)"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b|\blocalhost:\d+\b"), "<host>"),
    (re.compile(r"\bexecutor \d+\b"), "executor <id>"),
    (re.compile(r"\bport \d+\b"), "port <port>"),
)


def scrub_error_text(text: str, max_chars: int) -> str:
    """``text`` with application, executor and block manager ids, UUIDs, times, hosts, ports and absolute paths
    replaced by placeholders, its whitespace runs collapsed to single spaces, and cut to ``max_chars``, the last
    three ``...``, when longer."""
    for pattern, placeholder in _SCRUBS:
        text = pattern.sub(placeholder, text)
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def summarize_error(exception_class: str, exception_text: str) -> str:
    """The summary of a failed run's exception: the first line of ``exception_text`` without its
    ``exception_class`` prefix, then its deepest ``Caused by:`` line unless the first line already names that cause,
    scrubbed and cut to :data:`ERROR_SUMMARY_MAX_CHARS`. Raises on an empty text."""
    lines = exception_text.strip().splitlines()
    if not lines:
        raise ValueError(f"the {exception_class} carries no text to summarize")
    message = lines[0].removeprefix(f"{exception_class}: ")
    causes = [line.strip() for line in lines if line.strip().startswith(_CAUSE_PREFIX)]
    new_causes = [cause for cause in causes[-1:] if cause.removeprefix(_CAUSE_PREFIX) not in message]
    return scrub_error_text(" ".join([message, *new_causes]), ERROR_SUMMARY_MAX_CHARS)
