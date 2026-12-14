"""Simple LangGraph workflow for secure HR RAG question answering."""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph

from app.rag.pipeline import BasicRAGPipeline
from app.monitoring.langsmith_config import configure_langsmith
from app.security.access_control import AccessDenied, Role, authorize_question
from app.security.input_guard import check_question, is_greeting
from app.security.output_guard import guard_answer

from .state import HRRAGState

configure_langsmith()


def build_rag_graph(pipeline: BasicRAGPipeline):
    """Build and compile the validate → authorize → RAG → output-check graph."""

    def validate_input(state: HRRAGState) -> dict:
        decision = check_question(state.get("question", ""))
        if not decision.allowed:
            return {
                "answer": decision.reason,
                "security_status": {"allowed": False, "stage": "input", "reason": decision.reason},
            }
        return {"question": decision.sanitized_input}

    def check_access(state: HRRAGState) -> dict:
        try:
            role = authorize_question(state.get("role", Role.EMPLOYEE))
        except AccessDenied as exc:
            return {
                "answer": str(exc),
                "security_status": {"allowed": False, "stage": "access", "reason": str(exc)},
            }
        return {"role": role.value, "security_status": {"allowed": True, "stage": "access"}}

    def run_rag(state: HRRAGState) -> dict:
        result = pipeline.answer(state["question"], role=state.get("role", Role.EMPLOYEE))
        return {
            "intent": "greeting" if is_greeting(state["question"]) else "hr_question",
            "answer": result.answer,
            "retrieved_documents": [source.model_dump() for source in result.sources],
            "model": result.model,
            "retrieval_mode": result.retrieval_mode,
        }

    def validate_output(state: HRRAGState) -> dict:
        if state.get("intent") == "greeting":
            return {"security_status": {"allowed": True, "stage": "complete"}}
        answer = guard_answer(state.get("answer", ""), state.get("retrieved_documents", []))
        return {"answer": answer, "security_status": {"allowed": True, "stage": "complete"}}

    def route_after_input(state: HRRAGState) -> Literal["check_access", "end"]:
        return "check_access" if "security_status" not in state else "end"

    def route_after_access(state: HRRAGState) -> Literal["run_rag", "end"]:
        return "run_rag" if state.get("security_status", {}).get("allowed") else "end"

    workflow = StateGraph(HRRAGState)
    workflow.add_node("validate_input", validate_input)
    workflow.add_node("check_access", check_access)
    workflow.add_node("run_rag", run_rag)
    workflow.add_node("validate_output", validate_output)
    workflow.add_edge(START, "validate_input")
    workflow.add_conditional_edges(
        "validate_input", route_after_input, {"check_access": "check_access", "end": END}
    )
    workflow.add_conditional_edges(
        "check_access", route_after_access, {"run_rag": "run_rag", "end": END}
    )
    workflow.add_edge("run_rag", "validate_output")
    workflow.add_edge("validate_output", END)
    return workflow.compile()
