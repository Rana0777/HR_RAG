"""Service adapter between the HTTP API and the existing RAG pipeline."""

from __future__ import annotations

from functools import lru_cache

from langsmith import agent_address, tracing_context

from app.rag.pipeline import BasicRAGPipeline, RAGResponse
from app.monitoring.langsmith_config import get_agent_trace_metadata
from app.orchestration.graph import build_rag_graph
from app.security.access_control import Role


@lru_cache(maxsize=1)
def get_rag_pipeline() -> BasicRAGPipeline:
    """Create the default pipeline once per API process."""
    return BasicRAGPipeline()


@lru_cache(maxsize=1)
def get_rag_graph():
    """Compile the workflow once per API process."""
    return build_rag_graph(get_rag_pipeline())


def answer_question(question: str, *, role: Role | str = Role.EMPLOYEE) -> RAGResponse:
    """Run a question through the LangGraph workflow and return its API model."""
    metadata = get_agent_trace_metadata()
    address = agent_address(
        id=metadata["agent_id"], environment=metadata["environment"]
    )
    with tracing_context(address=address, metadata=metadata):
        state = get_rag_graph().invoke(
            {"question": question, "role": str(role)},
            config={
                "run_name": "secure-hr-rag-chat",
                "metadata": metadata,
            },
        )
    status = state.get("security_status", {})
    if not status.get("allowed"):
        if status.get("stage") == "access":
            from app.security.access_control import AccessDenied

            raise AccessDenied(state.get("answer", "Access denied."))
        raise ValueError(state.get("answer", "Question rejected."))
    return RAGResponse(
        question=state.get("question", question),
        answer=state.get("answer", ""),
        sources=state.get("retrieved_documents", []),
        model=state.get("model", "gpt-4o-mini"),
        retrieval_mode=state.get("retrieval_mode", "hybrid"),
    )
