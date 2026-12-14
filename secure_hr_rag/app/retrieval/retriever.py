"""FAISS-backed document retriever for Secure HR RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.ingestion.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_VECTOR_STORE_DIR,
    EmbeddingConfig,
    OpenAIEmbedder,
    VectorStore,
)


class RetrieverConfig(BaseModel):
    """Configuration for querying the HR vector database."""

    vector_store_dir: Path = Field(default=DEFAULT_VECTOR_STORE_DIR)
    embedding_model: str = Field(default=DEFAULT_EMBEDDING_MODEL)
    top_k: int = Field(default=4, gt=0)
    score_threshold: float | None = Field(default=None)
    openai_api_key: str | None = Field(default=None, repr=False)


class RetrievedChunk(BaseModel):
    """A retrieved document chunk with its similarity score and citation helper."""

    content: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def page_label(self) -> str | None:
        """Format page number or page range from metadata."""
        if "page_start" in self.metadata and "page_end" in self.metadata:
            start, end = self.metadata["page_start"], self.metadata["page_end"]
            return str(start) if start == end else f"{start}-{end}"
        if "page_number" in self.metadata:
            return str(self.metadata["page_number"])
        if "page" in self.metadata:
            return str(self.metadata["page"])
        return None

    @property
    def citation(self) -> str:
        """Human-readable section and page reference."""
        parts: list[str] = []
        if section := self.metadata.get("section_path"):
            parts.append(str(section))
        if page := self.page_label:
            parts.append(f"p. {page}")
        return " | ".join(parts) if parts else str(self.metadata.get("file_name") or "HR Handbook")


class HRRetriever:
    """Retrieves top-k relevant HR policy chunks from a persisted FAISS store."""

    def __init__(
        self,
        config: RetrieverConfig | None = None,
        *,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.config = config or RetrieverConfig()
        self._vector_store = vector_store

    def _get_store(self) -> VectorStore:
        if self._vector_store is None:
            embedder = OpenAIEmbedder(
                EmbeddingConfig(
                    model=self.config.embedding_model,
                    openai_api_key=self.config.openai_api_key,
                )
            )
            self._vector_store = VectorStore.load(
                self.config.vector_store_dir,
                embedder=embedder,
            )
        return self._vector_store

    def retrieve(self, query: str, *, k: int | None = None) -> list[RetrievedChunk]:
        """Return top-k relevant chunks for ``query``."""
        if not query or not query.strip():
            raise ValueError("Search query must not be empty.")

        top_k = k or self.config.top_k
        store = self._get_store()
        hits = store.similarity_search(query.strip(), k=top_k)

        results: list[RetrievedChunk] = []
        for doc, score in hits:
            if (
                self.config.score_threshold is not None
                and score < self.config.score_threshold
            ):
                continue
            results.append(
                RetrievedChunk(
                    content=doc.content,
                    score=float(score),
                    metadata=dict(doc.metadata),
                )
            )
        return results

    def as_langchain_retriever(self, *, k: int | None = None) -> Any:
        """Return a LangChain-compatible retriever over the FAISS index."""
        top_k = k or self.config.top_k
        store = self._get_store()
        if store._faiss_store is not None and hasattr(store._faiss_store, "as_retriever"):
            return store._faiss_store.as_retriever(search_kwargs={"k": top_k})

        from langchain_core.runnables import RunnableLambda

        return RunnableLambda(lambda query: self.retrieve(str(query), k=top_k))
