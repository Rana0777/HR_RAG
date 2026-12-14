"""Application entrypoint for Secure HR RAG."""

from fastapi import FastAPI

from app.api.chat import router as chat_router

app = FastAPI(
    title="Secure HR RAG",
    version="0.1.0",
    description="Role-aware, privacy-preserving HR Retrieval-Augmented Generation service.",
)

app.include_router(chat_router, tags=["chat"])


@app.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}
