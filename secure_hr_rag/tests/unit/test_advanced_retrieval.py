"""Unit tests for Phase 6 hybrid retrieval: Query Processing, BM25, RRF, Reranking."""

from __future__ import annotations

import unittest

from app.ingestion.embeddings import OpenAIEmbedder, VectorStore
from app.ingestion.pdf_loader import LoadedDocument
from app.rag.pipeline import BasicRAGPipeline, RAGConfig
from app.retrieval.advanced import (
    AdvancedRetriever,
    AdvancedRetrieverConfig,
    BM25Retriever,
    JinaReranker,
    QueryProcessor,
    reciprocal_rank_fusion,
)
from app.retrieval.retriever import HRRetriever, RetrievedChunk, RetrieverConfig


def _semantic_stub(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        low = text.lower()
        vectors.append(
            [
                float("pto" in low or "paid time off" in low or "vacation" in low),
                float("bereavement" in low or "funeral" in low),
                float("work from home" in low or "wfh" in low or "remote" in low),
                float("confidential" in low or "hipaa" in low),
            ]
        )
    return vectors


class TestAdvancedRetrieval(unittest.TestCase):
    """Verify QueryProcessor, BM25, RRF, Reranker, and pipeline integration."""

    def setUp(self) -> None:
        self.docs = [
            LoadedDocument(
                content="Section 8.3 PTO Accrual: Years 5-10 employees earn 160 hours annually.",
                metadata={
                    "chunk_id": "c_pto",
                    "section_path": "8 Paid Time-Off > 8.3 Paid Time-Off (PTO)",
                    "page_number": 38,
                },
            ),
            LoadedDocument(
                content="Form HR-402 is required for bereavement travel reimbursement.",
                metadata={
                    "chunk_id": "c_ber_form",
                    "section_path": "8 Paid Time-Off > 8.7 Bereavement",
                    "page_number": 39,
                },
            ),
            LoadedDocument(
                content="Employees may take 1 to 5 days of bereavement leave for immediate family.",
                metadata={
                    "chunk_id": "c_ber_main",
                    "section_path": "8 Paid Time-Off > 8.7 Bereavement",
                    "page_number": 39,
                },
            ),
            LoadedDocument(
                content="Work from home arrangements require supervisor approval.",
                metadata={
                    "chunk_id": "c_wfh",
                    "section_path": "5 Employment > 5.2 Work From Home (WFH)",
                    "page_number": 15,
                },
            ),
        ]
        self.store = VectorStore.from_chunks(
            self.docs,
            embedder=OpenAIEmbedder(embed_fn=_semantic_stub),
        )

    def test_query_processor_expands_hr_acronyms(self) -> None:
        qp = QueryProcessor()
        processed = qp.process("  What is the PTO policy? ")
        self.assertEqual(processed.normalized, "What is the PTO policy?")
        self.assertIn("paid", processed.bm25_tokens)
        self.assertIn("pto", processed.bm25_tokens)
        self.assertIn("vacation", processed.semantic_query)

        with self.assertRaises(ValueError):
            qp.process("   ")

    def test_bm25_matches_exact_form_code_and_keywords(self) -> None:
        bm25 = BM25Retriever(self.store.get_all_documents())
        hits = bm25.search(["form", "hr", "402"], k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].metadata["chunk_id"], "c_ber_form")

    def test_reciprocal_rank_fusion_merges_and_rewards_overlap(self) -> None:
        c1 = RetrievedChunk(content="doc A", score=0.9, metadata={"chunk_id": "A"})
        c2 = RetrievedChunk(content="doc B", score=0.8, metadata={"chunk_id": "B"})
        c3 = RetrievedChunk(content="doc C", score=9.0, metadata={"chunk_id": "C"})

        fused = reciprocal_rank_fusion(
            {"semantic": [c1, c2], "bm25": [c2, c3]},
            rrf_k=60,
        )
        # B appears in both lists (rank 2 + rank 1) so it outranks single-list rank-1 items
        self.assertEqual(fused[0].metadata["chunk_id"], "B")
        self.assertEqual(fused[0].metadata["semantic_rank"], 2)
        self.assertEqual(fused[0].metadata["bm25_rank"], 1)
        self.assertIn("rrf_score", fused[0].metadata)

    def test_local_reranker_fallback_and_custom_hook(self) -> None:
        reranker = JinaReranker(api_key=None)
        candidates = [
            RetrievedChunk(
                content="General policy note.",
                score=0.03,
                metadata={"chunk_id": "c1", "section_path": "General"},
            ),
            RetrievedChunk(
                content="Employees earn 160 hours PTO accrual for years 5-10.",
                score=0.02,
                metadata={"chunk_id": "c2", "section_path": "8.3 PTO Accrual"},
            ),
        ]
        # Force local fallback even if .env has JINA_API_KEY
        reranker.api_key = None
        ranked = reranker.rerank("PTO accrual years 5-10", candidates, top_n=2)
        self.assertEqual(ranked[0].metadata["chunk_id"], "c2")
        self.assertEqual(ranked[0].metadata["reranker"], "local-lexical-fallback")

        custom = JinaReranker(
            rerank_fn=lambda _q, cands, top_n: list(reversed(cands))[:top_n]
        )
        custom_ranked = custom.rerank("anything", candidates, top_n=1)
        self.assertEqual(custom_ranked[0].metadata["chunk_id"], "c2")

    def test_advanced_retriever_end_to_end_with_pipeline(self) -> None:
        semantic = HRRetriever(RetrieverConfig(top_k=4), vector_store=self.store)
        reranker = JinaReranker(api_key=None)
        reranker.api_key = None

        advanced = AdvancedRetriever(
            semantic_retriever=semantic,
            reranker=reranker,
            config=AdvancedRetrieverConfig(top_k=2, candidate_k=4, enable_rerank=True),
        )
        pipeline = BasicRAGPipeline(
            retriever=advanced,
            config=RAGConfig(top_k=2, retrieval_mode="hybrid"),
            llm_fn=lambda q, ctx: f"Answer based on context ({len(ctx)} chars) for {q}",
        )
        res = pipeline.answer("How much PTO for years 5-10?")

        self.assertEqual(res.retrieval_mode, "hybrid")
        self.assertGreaterEqual(len(res.sources), 1)
        self.assertEqual(res.sources[0].chunk_id, "c_pto")
        self.assertIsNotNone(res.sources[0].semantic_rank)
        self.assertIsNotNone(res.sources[0].bm25_rank)
        self.assertEqual(res.sources[0].reranker, "local-lexical-fallback")


if __name__ == "__main__":
    unittest.main()
