"""Unit tests for token-based recursive text chunking."""

from __future__ import annotations

import unittest
from pathlib import Path

from app.ingestion.chunking import ChunkingConfig, TextChunker, chunk_documents, chunk_text
from app.ingestion.pdf_loader import LoadedDocument, load_pdf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PDF = PROJECT_ROOT / "data" / "HR_RAG.pdf"


class TestChunking(unittest.TestCase):
    """Verify 500-token chunk size, 50-token overlap, and metadata preservation."""

    def test_defaults_are_500_tokens_with_50_overlap(self) -> None:
        cfg = ChunkingConfig()
        self.assertEqual(cfg.chunk_size, 500)
        self.assertEqual(cfg.chunk_overlap, 50)

    def test_overlap_must_be_smaller_than_chunk_size(self) -> None:
        with self.assertRaises(ValueError):
            ChunkingConfig(chunk_size=50, chunk_overlap=50)

    def test_chunk_text_respects_max_tokens_and_overlap(self) -> None:
        sentences = [f"Policy sentence number {i} explains employee benefits clearly." for i in range(120)]
        long_text = " ".join(sentences)

        chunker = TextChunker(ChunkingConfig(chunk_size=500, chunk_overlap=50))
        chunks = chunker.split_text(long_text)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(chunker.count_tokens(chunk), 500)

        # Adjacent chunks should share overlapping trailing/leading words
        first_tail = set(chunks[0].split()[-15:])
        second_head = set(chunks[1].split()[:25])
        self.assertTrue(first_tail & second_head)

    def test_split_documents_preserves_metadata_and_adds_chunk_stats(self) -> None:
        doc = LoadedDocument(
            content="\n\n".join(
                f"Paragraph {i}: Employees must submit time-off requests in advance."
                for i in range(70)
            ),
            metadata={
                "source": "HR_RAG.pdf",
                "file_name": "HR_RAG.pdf",
                "page_number": 38,
                "section_path": "8 Paid Time-Off > 8.5 Time off Guidelines",
            },
        )
        chunks = chunk_documents([doc], chunk_size=500, chunk_overlap=50)
        self.assertGreater(len(chunks), 1)
        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.metadata["page_number"], 38)
            self.assertEqual(
                chunk.metadata["section_path"], "8 Paid Time-Off > 8.5 Time off Guidelines"
            )
            self.assertEqual(chunk.metadata["chunk_index"], idx)
            self.assertEqual(chunk.metadata["doc_total_chunks"], len(chunks))
            self.assertLessEqual(chunk.metadata["token_count"], 500)

    def test_chunking_real_hr_rag_pdf(self) -> None:
        self.assertTrue(SAMPLE_PDF.exists(), f"Missing sample PDF: {SAMPLE_PDF}")
        sections = load_pdf(SAMPLE_PDF, granularity="section")
        chunks = chunk_documents(sections, chunk_size=500, chunk_overlap=50)

        self.assertGreaterEqual(len(chunks), len(sections))
        for chunk in chunks:
            self.assertGreater(chunk.metadata["token_count"], 0)
            self.assertLessEqual(chunk.metadata["token_count"], 500)
        self.assertTrue(any("| Length of Service | PTO Accrual |" in c.content for c in chunks))


if __name__ == "__main__":
    unittest.main()
