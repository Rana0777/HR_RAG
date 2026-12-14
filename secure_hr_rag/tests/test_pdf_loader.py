from pathlib import Path

import pytest

from app.ingestion.pdf_loader import PDFLoader, clean_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = PROJECT_ROOT / "data" / "HR_RAG.pdf"


def test_loader_reads_handbook_and_skips_toc_pages():
    assert SAMPLE_PDF.exists(), f"Missing sample handbook: {SAMPLE_PDF}"
    documents = PDFLoader().load(SAMPLE_PDF)
    pages = {document.metadata["page_number"] for document in documents}
    assert len(documents) == 44
    assert not pages.intersection({2, 3, 4, 5})


def test_loader_preserves_table_content():
    documents = PDFLoader().load(SAMPLE_PDF)
    page_38 = next(doc for doc in documents if doc.metadata["page_number"] == 38)
    assert "| Length of Service | PTO Accrual |" in page_38.content


def test_clean_text_removes_repeating_headers():
    raw = "Created 11/2005\nUpdated 3/21/2024\n15 | P a g e\nPolicy text."
    assert clean_text(raw) == "Policy text."


def test_loader_reports_missing_pdf():
    with pytest.raises(FileNotFoundError):
        PDFLoader().load(PROJECT_ROOT / "data" / "missing.pdf")
