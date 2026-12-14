"""State carried through the LangGraph HR question workflow."""

from __future__ import annotations

from typing import Any, TypedDict


class HRRAGState(TypedDict, total=False):
    question: str
    role: str
    intent: str
    retrieved_documents: list[Any]
    answer: str
    security_status: dict[str, Any]
    model: str
    retrieval_mode: str
