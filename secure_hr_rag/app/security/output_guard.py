"""Check that generated HR answers are grounded and cite retrieved sources."""

from __future__ import annotations

import re
from typing import Any

UNSUPPORTED_ANSWER = (
    "I don't know based on the HR handbook. I can answer questions covered by the handbook."
)
_CITATION_RE = re.compile(r"\b(?:source\s*\d+|p(?:age)?\.?\s*\d+|section\s+[\w.]+)\b", re.I)


def guard_answer(answer: str, sources: list[Any]) -> str:
    """Return an answer only when sources exist and the answer cites one."""
    text = answer.strip() if isinstance(answer, str) else ""
    if not text or not sources or not _CITATION_RE.search(text):
        return UNSUPPORTED_ANSWER
    return text
