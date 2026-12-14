"""Unit tests for the layout-aware PDF loader."""

from __future__ import annotations

import unittest
from pathlib import Path

from app.ingestion.pdf_loader import PDFLoader, clean_text, load_pdf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PDF = PROJECT_ROOT / "data" / "HR_RAG.pdf"


class TestPDFLoader(unittest.TestCase):
    """Verify PDF parsing, cleanup, table extraction, and section metadata."""

    page_docs = []
    section_docs = []

    @classmethod
    def setUpClass(cls) -> None:
        if SAMPLE_PDF.exists():
            loader = PDFLoader(skip_toc=True)
            cls.page_docs = loader.load(SAMPLE_PDF, granularity="page")
            cls.section_docs = loader.load(SAMPLE_PDF, granularity="section")

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_pdf(PROJECT_ROOT / "data" / "does_not_exist.pdf")

    def test_clean_text_strips_running_headers(self) -> None:
        raw = "Created 11/2005\nUpdated 3/21/2024\n15 | P a g e\n\nActual policy text."
        self.assertEqual(clean_text(raw), "Actual policy text.")

    def test_load_hr_rag_pdf_pages_and_toc_skipping(self) -> None:
        self.assertTrue(SAMPLE_PDF.exists(), f"Missing test PDF: {SAMPLE_PDF}")
        docs = self.page_docs

        # 48 total pages minus 4 TOC pages (pages 2-5) = 44 content pages
        self.assertEqual(len(docs), 44)
        page_numbers = [d.metadata["page_number"] for d in docs]
        for toc_page in (2, 3, 4, 5):
            self.assertNotIn(toc_page, page_numbers)

        # Running headers/footers must be stripped
        for doc in docs:
            self.assertNotIn("Created 11/2005", doc.content)
            self.assertNotIn("Updated 3/21/2024", doc.content)
            self.assertNotRegex(doc.content, r"\b\d+\s*\|\s*P\s*a\s*g\s*e\b")

    def test_table_and_prose_separation_on_pages_38_and_39(self) -> None:
        by_page = {d.metadata["page_number"]: d for d in self.page_docs}

        page_38 = by_page[38]
        self.assertTrue(page_38.metadata["has_tables"])
        self.assertIn("| Length of Service | PTO Accrual |", page_38.content)
        self.assertIn("| Year 1 | 80 Hours |", page_38.content)

        # Page 39 contains justified prose that must not be misclassified as a table
        page_39 = by_page[39]
        self.assertFalse(page_39.metadata["has_tables"])
        self.assertIn("Bereavement", page_39.content)

    def test_section_granularity_and_hierarchy(self) -> None:
        sections = self.section_docs
        self.assertGreater(len(sections), 30)
        paths = [s.metadata.get("section_path") for s in sections if s.metadata.get("section_path")]
        self.assertTrue(any("1 Welcome" in p for p in paths))
        self.assertTrue(any("8.4 Personal Time" in p for p in paths))
        self.assertTrue(any("5.12.1 Service Documentation" in p for p in paths))


if __name__ == "__main__":
    unittest.main()
