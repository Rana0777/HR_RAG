"""Unit tests for FAISS retrieval, prompt formatting, and BasicRAGPipeline."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from app.ingestion.embeddings import OpenAIEmbedder, VectorStore
from app.ingestion.pdf_loader import LoadedDocument
from app.rag.pipeline import BasicRAGPipeline, RAGConfig, run_terminal_chat
from app.rag.prompts import format_context, render_messages
from app.retrieval.retriever import HRRetriever, RetrievedChunk, RetrieverConfig


def _topic_embed(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        low = text.lower()
        vectors.append(
            [
                float("pto" in low or "accrual" in low),
                float("bereavement" in low or "funeral" in low),
                float("wfh" in low or "remote" in low),
            ]
        )
    return vectors


class TestBasicRAG(unittest.TestCase):
    """Verify retriever, prompt formatting, and end-to-end RAG flow."""

    def setUp(self) -> None:
        embedder = OpenAIEmbedder(embed_fn=_topic_embed)
        chunks = [
            LoadedDocument(
                content="Years 5-10 employees accrue 160 hours of PTO annually.",
                metadata={
                    "chunk_id": "pto_38",
                    "section_path": "8 Paid Time-Off > 8.3 Paid Time-Off (PTO)",
                    "page_number": 38,
                },
            ),
            LoadedDocument(
                content="Eligible employees receive 1 to 5 days of bereavement leave.",
                metadata={
                    "chunk_id": "ber_39",
                    "section_path": "8 Paid Time-Off > 8.7 Bereavement",
                    "page_start": 39,
                    "page_end": 40,
                },
            ),
        ]
        self.store = VectorStore.from_chunks(chunks, embedder=embedder)

    def test_retriever_returns_ranked_chunks_and_citations(self) -> None:
        retriever = HRRetriever(RetrieverConfig(top_k=2), vector_store=self.store)
        hits = retriever.retrieve("How much PTO accrual for 5 years?")
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].metadata["chunk_id"], "pto_38")
        self.assertIn("p. 38", hits[0].citation)

        with self.assertRaises(ValueError):
            retriever.retrieve("   ")

    def test_retriever_score_threshold_filters_low_matches(self) -> None:
        retriever = HRRetriever(
            RetrieverConfig(top_k=2, score_threshold=0.9),
            vector_store=self.store,
        )
        hits = retriever.retrieve("remote WFH schedule")
        self.assertEqual(hits, [])

    def test_format_context_and_render_messages(self) -> None:
        chunk = RetrievedChunk(
            content="Years 5-10: 160 Hours",
            score=0.95,
            metadata={"section_path": "8.3 PTO", "page_number": 38},
        )
        context = format_context([chunk])
        self.assertIn("[Source 1 | 8.3 PTO | p. 38]", context)
        self.assertIn("Years 5-10: 160 Hours", context)

        messages = render_messages("How much PTO?", context)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("How much PTO?", messages[1]["content"])

    def test_basic_rag_pipeline_answers_with_citations(self) -> None:
        retriever = HRRetriever(RetrieverConfig(top_k=2), vector_store=self.store)
        captured: dict[str, str] = {}

        def fake_llm(question: str, context: str) -> str:
            captured["question"] = question
            captured["context"] = context
            return "Employees with 5-10 years accrue 160 hours of PTO (Section 8.3, p. 38)."

        pipeline = BasicRAGPipeline(
            retriever=retriever,
            config=RAGConfig(llm_model="gpt-4o-mini", top_k=2),
            llm_fn=fake_llm,
        )
        res = pipeline.answer("How many PTO hours after 5 years?")

        self.assertIn("160 hours", res.answer)
        self.assertEqual(res.model, "gpt-4o-mini")
        self.assertEqual(len(res.sources), 2)
        self.assertEqual(res.sources[0].chunk_id, "pto_38")
        self.assertEqual(res.sources[0].page, "38")
        self.assertIn("160 hours of PTO", captured["context"])

    def test_basic_rag_handles_no_results_without_calling_llm(self) -> None:
        retriever = HRRetriever(
            RetrieverConfig(top_k=2, score_threshold=0.95),
            vector_store=self.store,
        )

        def fail_if_called(_q: str, _c: str) -> str:
            raise AssertionError("LLM should not be called when retrieval returns nothing")

        pipeline = BasicRAGPipeline(retriever=retriever, llm_fn=fail_if_called)
        res = pipeline.answer("What is the remote WFH policy?")
        self.assertEqual(res.sources, [])
        self.assertIn("don't know", res.answer.lower())

    def test_run_terminal_chat_answers_and_exits(self) -> None:
        retriever = HRRetriever(RetrieverConfig(top_k=1), vector_store=self.store)
        pipeline = BasicRAGPipeline(
            retriever=retriever,
            llm_fn=lambda q, _c: f"Mock answer for: {q} (Section 8.3, p. 38)",
        )
        stdout = io.StringIO()
        with (
            patch("builtins.input", side_effect=["", "How much PTO?", "exit"]),
            redirect_stdout(stdout),
        ):
            run_terminal_chat(pipeline)

        output = stdout.getvalue()
        self.assertIn("Mock answer for: How much PTO?", output)
        self.assertIn("Exiting HR RAG Q&A.", output)


if __name__ == "__main__":
    unittest.main()
