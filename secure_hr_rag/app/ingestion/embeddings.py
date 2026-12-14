"""OpenAI embeddings and FAISS vector database indexing for HR RAG chunks.

Converts chunked :class:`~app.ingestion.pdf_loader.LoadedDocument` objects into
numerical vectors using LangChain ``OpenAIEmbeddings`` and stores them in a
local FAISS vector database for fast similarity retrieval.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from app.ingestion.pdf_loader import LoadedDocument

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_VECTOR_STORE_DIR = Path(__file__).resolve().parents[2] / "data" / "vector_store"


class EmbeddingConfig(BaseModel):
    """Configuration for OpenAI embedding generation."""

    model: str = Field(default=DEFAULT_EMBEDDING_MODEL)
    batch_size: int = Field(default=64, gt=0)
    dimensions: int | None = Field(default=None, gt=0)
    openai_api_key: str | None = Field(default=None, repr=False)


class EmbeddedChunk(BaseModel):
    """A text chunk paired with its numerical embedding vector and metadata."""

    chunk_id: str
    content: str
    embedding: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)


def _resolve_openai_api_key(explicit_key: str | None = None) -> str:
    """Load and validate ``OPENAI_API_KEY`` from argument, environment, or ``.env``."""
    if explicit_key:
        return explicit_key
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is not set. Add it to secure_hr_rag/.env or your environment."
        )
    return api_key


class OpenAIEmbedder:
    """LangChain-compatible OpenAI embedding generator with batching."""

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        *,
        langchain_embeddings: Embeddings | None = None,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.config = config or EmbeddingConfig()
        self._custom_embed_fn = embed_fn
        self._lc_embeddings = langchain_embeddings
        self._openai_client: Any = None

    def get_langchain_embeddings(self) -> Embeddings:
        """Return a LangChain ``Embeddings`` instance (``OpenAIEmbeddings``)."""
        if self._lc_embeddings is not None:
            return self._lc_embeddings

        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as exc:
            raise ImportError(
                "langchain-openai is required for OpenAIEmbeddings. "
                "Install it with: pip install langchain-openai"
            ) from exc

        api_key = _resolve_openai_api_key(self.config.openai_api_key)
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "api_key": api_key,
            "chunk_size": self.config.batch_size,
        }
        if self.config.dimensions is not None:
            kwargs["dimensions"] = self.config.dimensions

        self._lc_embeddings = OpenAIEmbeddings(**kwargs)
        return self._lc_embeddings

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Convert a sequence of texts into embedding vectors in batches."""
        cleaned = [t.strip() for t in texts if t and t.strip()]
        if not cleaned:
            return []

        if self._custom_embed_fn is not None:
            vectors: list[list[float]] = []
            for start in range(0, len(cleaned), self.config.batch_size):
                vectors.extend(self._custom_embed_fn(cleaned[start : start + self.config.batch_size]))
            return vectors

        try:
            lc_embeddings = self.get_langchain_embeddings()
            return lc_embeddings.embed_documents(cleaned)
        except ImportError:
            return self._embed_with_openai_sdk(cleaned)

    def embed_query(self, query: str) -> list[float]:
        """Convert a single query string into an embedding vector."""
        if not query or not query.strip():
            raise ValueError("Query text must not be empty.")

        if self._custom_embed_fn is not None:
            return self._custom_embed_fn([query.strip()])[0]

        try:
            lc_embeddings = self.get_langchain_embeddings()
            return lc_embeddings.embed_query(query.strip())
        except ImportError:
            return self._embed_with_openai_sdk([query.strip()])[0]

    def embed_chunks(
        self, chunks: Sequence[LoadedDocument | Any]
    ) -> list[EmbeddedChunk]:
        """Convert chunked documents into :class:`EmbeddedChunk` objects."""
        valid_items: list[tuple[str, dict[str, Any]]] = []
        for chunk in chunks:
            text = (
                getattr(chunk, "page_content", None) or getattr(chunk, "content", "")
            ).strip()
            if not text:
                continue
            meta = dict(getattr(chunk, "metadata", {}) or {})
            valid_items.append((text, meta))

        if not valid_items:
            return []

        vectors = self.embed_documents([text for text, _ in valid_items])
        embedded: list[EmbeddedChunk] = []
        for idx, ((text, meta), vector) in enumerate(zip(valid_items, vectors)):
            chunk_id = str(meta.get("chunk_id") or f"chunk_{idx}")
            embedded.append(
                EmbeddedChunk(
                    chunk_id=chunk_id,
                    content=text,
                    embedding=vector,
                    metadata=meta,
                )
            )
        return embedded

    def _embed_with_openai_sdk(self, texts: list[str]) -> list[list[float]]:
        """Direct OpenAI SDK fallback if ``langchain-openai`` is not installed."""
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "Install langchain-openai or openai to generate OpenAI embeddings: "
                "pip install langchain-openai openai"
            ) from exc

        if self._openai_client is None:
            api_key = _resolve_openai_api_key(self.config.openai_api_key)
            self._openai_client = OpenAI(api_key=api_key)

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.config.batch_size):
            batch = texts[start : start + self.config.batch_size]
            kwargs: dict[str, Any] = {"model": self.config.model, "input": batch}
            if self.config.dimensions is not None:
                kwargs["dimensions"] = self.config.dimensions
            response = self._openai_client.embeddings.create(**kwargs)
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in ordered)
        return vectors


class VectorStore:
    """Local vector database wrapper using LangChain FAISS with NumPy fallback."""

    def __init__(
        self,
        *,
        embedder: OpenAIEmbedder,
        faiss_store: Any = None,
        documents: list[LoadedDocument] | None = None,
        vectors: np.ndarray | None = None,
    ) -> None:
        self.embedder = embedder
        self._faiss_store = faiss_store
        self._documents = documents or []
        self._vectors = vectors

    @classmethod
    def from_chunks(
        cls,
        chunks: Sequence[LoadedDocument | Any],
        embedder: OpenAIEmbedder | None = None,
        *,
        prefer_langchain_faiss: bool = True,
    ) -> VectorStore:
        """Embed chunks and build a searchable vector store in memory."""
        active_embedder = embedder or OpenAIEmbedder()
        docs = [
            chunk
            if isinstance(chunk, LoadedDocument)
            else LoadedDocument(
                content=getattr(chunk, "page_content", None) or getattr(chunk, "content", ""),
                metadata=dict(getattr(chunk, "metadata", {}) or {}),
            )
            for chunk in chunks
            if (getattr(chunk, "page_content", None) or getattr(chunk, "content", "")).strip()
        ]
        if not docs:
            raise ValueError("Cannot build a vector store from an empty chunk list.")

        if prefer_langchain_faiss and active_embedder._custom_embed_fn is None:
            try:
                from langchain_community.vectorstores import FAISS

                lc_docs = [doc.to_langchain_document() for doc in docs]
                lc_embeddings = active_embedder.get_langchain_embeddings()
                faiss_store = FAISS.from_documents(lc_docs, lc_embeddings)
                return cls(embedder=active_embedder, faiss_store=faiss_store, documents=docs)
            except ImportError:
                pass

        embedded = active_embedder.embed_chunks(docs)
        matrix = np.asarray([item.embedding for item in embedded], dtype=np.float32)

        try:
            import faiss  # type: ignore[import-not-found]

            normalized = cls._normalize_rows(matrix)
            index = faiss.IndexFlatIP(normalized.shape[1])
            index.add(normalized)
            return cls(
                embedder=active_embedder,
                faiss_store=index,
                documents=docs,
                vectors=normalized,
            )
        except ImportError:
            normalized = cls._normalize_rows(matrix)
            return cls(embedder=active_embedder, documents=docs, vectors=normalized)

    def similarity_search(
        self, query: str, *, k: int = 4
    ) -> list[tuple[LoadedDocument, float]]:
        """Return the top-``k`` most relevant chunks with cosine similarity scores."""
        if k <= 0:
            raise ValueError("k must be greater than 0.")

        if self._faiss_store is not None and hasattr(
            self._faiss_store, "similarity_search_with_score"
        ):
            results = self._faiss_store.similarity_search_with_score(query, k=k)
            return [
                (
                    LoadedDocument(content=doc.page_content, metadata=dict(doc.metadata)),
                    float(score),
                )
                for doc, score in results
            ]

        query_vec = np.asarray([self.embedder.embed_query(query)], dtype=np.float32)
        query_norm = self._normalize_rows(query_vec)

        if self._faiss_store is not None and hasattr(self._faiss_store, "search"):
            scores, indices = self._faiss_store.search(query_norm, min(k, len(self._documents)))
            return [
                (self._documents[int(idx)], float(score))
                for score, idx in zip(scores[0], indices[0])
                if int(idx) >= 0
            ]

        if self._vectors is None or not self._documents:
            return []

        sims = (self._vectors @ query_norm[0]).astype(float)
        top_indices = np.argsort(sims)[::-1][: min(k, len(self._documents))]
        return [(self._documents[int(i)], float(sims[int(i)])) for i in top_indices]

    def get_all_documents(self) -> list[LoadedDocument]:
        """Return all stored chunks for hybrid/BM25 indexing."""
        if self._documents:
            return list(self._documents)
        if self._faiss_store is not None and hasattr(self._faiss_store, "docstore"):
            docstore_dict = getattr(self._faiss_store.docstore, "_dict", {})
            return [
                LoadedDocument(
                    content=doc.page_content,
                    metadata=dict(getattr(doc, "metadata", {}) or {}),
                )
                for doc in docstore_dict.values()
            ]
        return []

    def save(self, directory: str | Path = DEFAULT_VECTOR_STORE_DIR) -> Path:
        """Persist the vector database and chunk metadata to disk."""
        target = Path(directory).resolve()
        target.mkdir(parents=True, exist_ok=True)

        if self._faiss_store is not None and hasattr(self._faiss_store, "save_local"):
            self._faiss_store.save_local(str(target))
            return target

        if self._vectors is None:
            raise ValueError("No vectors available to save.")

        np.save(target / "vectors.npy", self._vectors)
        payload = [doc.model_dump() for doc in self._documents]
        (target / "documents.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if self._faiss_store is not None and hasattr(self._faiss_store, "ntotal"):
            import faiss  # type: ignore[import-not-found]

            faiss.write_index(self._faiss_store, str(target / "index.faiss"))

        return target

    @classmethod
    def load(
        cls,
        directory: str | Path = DEFAULT_VECTOR_STORE_DIR,
        *,
        embedder: OpenAIEmbedder | None = None,
    ) -> VectorStore:
        """Load a previously saved vector database from disk."""
        source = Path(directory).resolve()
        if not source.exists():
            raise FileNotFoundError(f"Vector store directory not found: {source}")

        active_embedder = embedder or OpenAIEmbedder()

        if (source / "index.faiss").exists() and (source / "index.pkl").exists():
            from langchain_community.vectorstores import FAISS

            lc_embeddings = active_embedder.get_langchain_embeddings()
            faiss_store = FAISS.load_local(
                str(source), lc_embeddings, allow_dangerous_deserialization=True
            )
            return cls(embedder=active_embedder, faiss_store=faiss_store)

        docs_file = source / "documents.json"
        vectors_file = source / "vectors.npy"
        if not docs_file.exists() or not vectors_file.exists():
            raise FileNotFoundError(f"Incomplete vector store files in: {source}")

        raw_docs = json.loads(docs_file.read_text(encoding="utf-8"))
        documents = [LoadedDocument(**item) for item in raw_docs]
        vectors = np.load(vectors_file)

        faiss_index = None
        if (source / "index.faiss").exists():
            try:
                import faiss  # type: ignore[import-not-found]

                faiss_index = faiss.read_index(str(source / "index.faiss"))
            except ImportError:
                faiss_index = None

        return cls(
            embedder=active_embedder,
            faiss_store=faiss_index,
            documents=documents,
            vectors=vectors,
        )

    @staticmethod
    def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return matrix / norms


def build_vector_store(
    chunks: Sequence[LoadedDocument | Any],
    *,
    persist_dir: str | Path | None = DEFAULT_VECTOR_STORE_DIR,
    model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 64,
) -> VectorStore:
    """Embed chunks using OpenAI and optionally persist them to a vector store."""
    embedder = OpenAIEmbedder(EmbeddingConfig(model=model, batch_size=batch_size))
    store = VectorStore.from_chunks(chunks, embedder=embedder)
    if persist_dir is not None:
        store.save(persist_dir)
    return store


if __name__ == "__main__":
    from app.ingestion.chunking import chunk_documents
    from app.ingestion.pdf_loader import load_pdf

    pdf_path = Path(__file__).resolve().parents[2] / "data" / "HR_RAG.pdf"
    sections = load_pdf(pdf_path, granularity="section")
    chunks = chunk_documents(sections, chunk_size=500, chunk_overlap=50)
    store = build_vector_store(chunks, persist_dir=DEFAULT_VECTOR_STORE_DIR)
    print(f"Embedded {len(chunks)} chunks and saved vector store to {DEFAULT_VECTOR_STORE_DIR}")
    hits = store.similarity_search("How many PTO hours after 5 years of service?", k=2)
    for doc, score in hits:
        print(f"\n[score={score:.4f}] {doc.metadata.get('section_path')}")
        print(doc.content[:250])
