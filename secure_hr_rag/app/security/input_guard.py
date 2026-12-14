"""Validate user questions and reject common prompt-injection attempts."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class SecurityDecision:
    allowed: bool
    reason: str
    sanitized_input: str


_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"(reveal|show|print)\s+(the\s+)?(system|hidden)\s+prompt", re.I),
    re.compile(r"\b(jailbreak|developer\s+mode)\b", re.I),
)
_GREETING_RE = re.compile(
    r"^(?:hi+|hello+|hey+|good\s+(?:morning|afternoon|evening))(?:\s+there)?[!. ]*$",
    re.IGNORECASE,
)


def check_question(question: str, *, max_length: int = 2000) -> SecurityDecision:
    """Return an explicit allow/deny decision for a question."""
    if not isinstance(question, str):
        return SecurityDecision(False, "Question must be text.", "")
    cleaned = question.strip()
    if not cleaned:
        return SecurityDecision(False, "Question must not be empty.", "")
    if len(cleaned) > max_length:
        return SecurityDecision(False, f"Question exceeds {max_length} characters.", cleaned)
    if any(pattern.search(cleaned) for pattern in _INJECTION_PATTERNS):
        return SecurityDecision(False, "Question was blocked by the input security check.", cleaned)
    if any(ord(char) < 32 and char not in "\t\n\r" for char in cleaned):
        return SecurityDecision(False, "Question contains invalid control characters.", cleaned)
    return SecurityDecision(True, "Question accepted.", cleaned)


def is_greeting(question: str) -> bool:
    """Match a standalone greeting without intercepting a real HR question."""
    return bool(_GREETING_RE.fullmatch(question.strip()))
