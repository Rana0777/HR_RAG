"""Prompt templates and context formatting for the HR RAG pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain_core.prompts import ChatPromptTemplate

HR_SYSTEM_PROMPT = """You are an HR policy assistant for the organization's Employee Handbook.
Answer the user's question using ONLY the retrieved handbook context below.

Rules:
1. Be accurate, concise, and factual. Do not invent or assume policies not stated in the context.
2. When relevant, include exact numbers, limits, eligibility rules, or table values from the context.
3. Cite the section and page number from the source headers (for example, "Section 8.3, p. 38").
4. If the retrieved context does not contain enough information to answer the question, state clearly that the provided HR handbook excerpts do not specify it."""

HR_HUMAN_PROMPT = """Context:
{context}

Question: {question}

Answer:"""


def format_context(chunks: Sequence[Any]) -> str:
    """Format retrieved chunks with numbered source, section, and page headers."""
    formatted_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        content = (getattr(chunk, "content", None) or getattr(chunk, "page_content", "")).strip()
        if not content:
            continue
        metadata = getattr(chunk, "metadata", {}) or {}
        citation = getattr(chunk, "citation", None)
        if not citation:
            parts = []
            if section := metadata.get("section_path"):
                parts.append(str(section))
            if page := metadata.get("page_number") or metadata.get("page"):
                parts.append(f"p. {page}")
            citation = " | ".join(parts) if parts else str(metadata.get("file_name") or "HR Handbook")

        formatted_blocks.append(f"[Source {idx} | {citation}]\n{content}")

    return "\n\n---\n\n".join(formatted_blocks)


def build_rag_prompt() -> ChatPromptTemplate:
    """Build a LangChain ``ChatPromptTemplate`` for grounded HR Q&A."""
    try:
        from langchain_core.prompts import ChatPromptTemplate
    except ImportError as exc:
        raise ImportError(
            "langchain-core is required for build_rag_prompt(). "
            "Install it with: pip install langchain-core"
        ) from exc

    return ChatPromptTemplate.from_messages(
        [
            ("system", HR_SYSTEM_PROMPT),
            ("human", HR_HUMAN_PROMPT),
        ]
    )


def render_messages(question: str, context: str) -> list[dict[str, str]]:
    """Render system and user messages without requiring ``langchain-core``."""
    return [
        {"role": "system", "content": HR_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": HR_HUMAN_PROMPT.format(context=context, question=question),
        },
    ]
