"""Chat endpoint for the HR RAG service."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas.chat_schema import ChatRequest, ChatResponse
from app.security.access_control import AccessDenied
from app.services.rag_service import answer_question

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer an HR policy question with retrieved handbook sources."""
    try:
        result = answer_question(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AccessDenied as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        # Avoid exposing provider keys, paths, or internal trace details to clients.
        raise HTTPException(
            status_code=503,
            detail="HR answer service is temporarily unavailable.",
        ) from exc
    return ChatResponse.model_validate(result.model_dump())
