"""RAG orchestration and prompt templates package."""

from app.rag.pipeline import (
    BasicRAGPipeline,
    RAGConfig,
    RAGResponse,
    RAGSource,
    ask_hr,
    run_terminal_chat,
)
from app.rag.prompts import (
    HR_HUMAN_PROMPT,
    HR_SYSTEM_PROMPT,
    build_rag_prompt,
    format_context,
    render_messages,
)

__all__ = [
    "BasicRAGPipeline",
    "HR_HUMAN_PROMPT",
    "HR_SYSTEM_PROMPT",
    "RAGConfig",
    "RAGResponse",
    "RAGSource",
    "ask_hr",
    "build_rag_prompt",
    "format_context",
    "render_messages",
    "run_terminal_chat",
]
