"""Unit tests for OpenAI embeddings and vector database indexing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.ingestion.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingConfig,
    OpenAIEmbedder,
    VectorStore,
    _resolve_openai_api_key,
)
from app.ingestion.pdf_loader import LoadedDocument


def _keyword_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic 4D embedding stub based on HR topic keywords."""
    vectors: list[list[float]] = []
    for text in texts:
        low = text.lower()
        vectors.append(
            [
                float("pto" in low or "accrual" in low or "vacation" in low),
                float("bereavement" in low or "funeral" in low),
                float("work from home" in low or "wfh" in low or "remote" in low),
                float("hipaa" in low or "confidential" in low),
            ]
        )
    return vectors


class TestEmbeddingsAndVectorStore(unittest.TestCase):
    """Verify batched embedding generation, FAISS/NumPy indexing, and persistence."""

    def test_config_defaults(self) -> None:
        cfg = EmbeddingConfig()
        self.assertEqual(cfg.model, DEFAULT_EMBEDDING_MODEL)
        self.assertEqual(cfg.batch_size, 64)

    def test_resolve_openai_api_key_explicit_and_env(self) -> None:
        self.assertEqual(_resolve_openai_api_key("test-key-123"), "test-key-123")
        env_key = _resolve_openai_api_key()
        self.assertTrue(len(env_key) > 0)

    def test_embedder_batches_and_preserves_metadata(self) -> None:
        batch_sizes: list[int] = []

        def tracked_embed(batch: list[str]) -> list[list[float]]:
            batch_sizes.append(len(batch))
            return _keyword_embed(batch)

        embedder = OpenAIEmbedder(
            EmbeddingConfig(batch_size=2),
            embed_fn=tracked_embed,
        )
        chunks = [
            LoadedDocument(
                content=f"PTO accrual policy chunk {i}",
                metadata={"chunk_id": f"c_{i}", "page_number": i + 1},
            )
            for i in range(5)
        ]

        embedded = embedder.embed_chunks(chunks)
        self.assertEqual(batch_sizes, [2, 2, 1])
        self.assertEqual(len(embedded), 5)
        self.assertEqual(embedded[0].chunk_id, "c_0")
        self.assertEqual(embedded[0].metadata["page_number"], 1)
        self.assertEqual(len(embedded[0].embedding), 4)

    def test_embed_query_rejects_empty(self) -> None:
        embedder = OpenAIEmbedder(embed_fn=_keyword_embed)
        with self.assertRaises(ValueError):
            embedder.embed_query("   ")

    def test_vector_store_search_and_save_load_roundtrip(self) -> None:
        embedder = OpenAIEmbedder(embed_fn=_keyword_embed)
        chunks = [
            LoadedDocument(
                content="Employees earn 160 hours of PTO accrual after 5 years.",
                metadata={"chunk_id": "pto_1", "section_path": "8 Paid Time-Off"},
            ),
            LoadedDocument(
                content="Paid bereavement leave allows time off to attend a funeral.",
                metadata={"chunk_id": "ber_1", "section_path": "8.7 Bereavement"},
            ),
            LoadedDocument(
                content="Work from home (WFH) requires supervisor approval for remote days.",
                metadata={"chunk_id": "wfh_1", "section_path": "5.2 Work From Home"},
            ),
        ]

        store = VectorStore.from_chunks(chunks, embedder=embedder)
        hits = store.similarity_search("What is the PTO accrual policy?", k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0][0].metadata["chunk_id"], "pto_1")
        self.assertGreater(hits[0][1], hits[1][1])

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = store.save(Path(tmpdir) / "vs")
            reloaded = VectorStore.load(saved_path, embedder=embedder)
            reloaded_hits = reloaded.similarity_search("remote WFH policy", k=1)
            self.assertEqual(len(reloaded_hits), 1)
            self.assertEqual(reloaded_hits[0][0].metadata["chunk_id"], "wfh_1")

    def test_vector_store_rejects_empty_chunks(self) -> None:
        embedder = OpenAIEmbedder(embed_fn=_keyword_embed)
        with self.assertRaises(ValueError):
            VectorStore.from_chunks([], embedder=embedder)


if __name__ == "__main__":
    unittest.main()
