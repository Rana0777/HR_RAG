"""Pydantic models for the HR chat API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["How much PTO do I accrue?"])


class ChatSource(BaseModel):
    chunk_id: str | None = None
    section_path: str | None = None
    page: str | None = None
    score: float
    excerpt: str


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[ChatSource] = Field(default_factory=list)
    model: str
    retrieval_mode: str
