"""Simple, fast PDF loader for text and table HR documents using PyMuPDF."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import fitz  # PyMuPDF
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from langchain_core.documents import Document as LangChainDocument

_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^Created\s+\d{1,2}/\d{2,4}$", re.IGNORECASE),
    re.compile(r"^Updated\s+\d{1,2}/\d{1,2}/\d{2,4}$", re.IGNORECASE),
    re.compile(r"^\d+\s*\|\s*P\s*a\s*g\s*e$", re.IGNORECASE),
    re.compile(r"^Page\s+\d+(?:\s+of\s+\d+)?$", re.IGNORECASE),
)
_TOC_LINE_RE = re.compile(r"^.+?\.{4,}\s*\d+\s*$")
_SECTION_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,2})\s+([A-Z0-9][^\n]{1,120})$")
_PURE_NUM_RE = re.compile(r"^(\d{1,2})$")
_BULLET_RE = re.compile(r"^[•●◦▪▫]\s*")


class LoadedDocument(BaseModel):
    """Cleaned text/table unit returned by :class:`PDFLoader`."""

    content: str = Field(..., description="Cleaned text or Markdown content.")
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def page_content(self) -> str:
        """Alias matching LangChain's ``Document.page_content``."""
        return self.content

    def to_langchain_document(self) -> LangChainDocument:
        """Convert to a ``langchain_core.documents.Document``."""
        try:
            from langchain_core.documents import Document
        except ImportError as exc:
            raise ImportError(
                "langchain-core is required for to_langchain_document(). "
                "Install it with: pip install langchain-core"
            ) from exc
        return Document(page_content=self.content, metadata=dict(self.metadata))


class PDFLoader:
    """Fast PyMuPDF loader for digital PDFs containing text and tables."""

    def __init__(self, *, skip_toc: bool = True, extract_tables: bool = True) -> None:
        self.skip_toc = skip_toc
        self.extract_tables = extract_tables

    def load(
        self,
        file_path: str | Path,
        *,
        granularity: Literal["page", "section"] = "page",
    ) -> list[LoadedDocument]:
        """Parse a PDF into cleaned page-level or section-level documents."""
        path = Path(file_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {path.name}")

        pages: list[LoadedDocument] = []
        section_state: dict[str, str | None] = {
            "section_number": None,
            "section_title": None,
            "subsection_number": None,
            "subsection_title": None,
            "subsubsection_number": None,
            "subsubsection_title": None,
        }

        with fitz.open(path) as pdf:
            total_pages = len(pdf)
            doc_title = (pdf.metadata or {}).get("title") or path.stem

            for idx, page in enumerate(pdf):
                parsed = self._parse_page(
                    page=page,
                    page_number=idx + 1,
                    total_pages=total_pages,
                    file_path=path,
                    doc_title=doc_title,
                    section_state=section_state,
                )
                if parsed is None:
                    continue
                if self.skip_toc and parsed.metadata.get("is_toc"):
                    continue
                if parsed.content.strip():
                    pages.append(parsed)

        if granularity == "page":
            return pages
        if granularity == "section":
            return self._group_by_section(pages)
        raise ValueError(f"Unsupported granularity: {granularity!r}")

    def load_directory(
        self,
        directory: str | Path,
        *,
        recursive: bool = True,
        granularity: Literal["page", "section"] = "page",
    ) -> list[LoadedDocument]:
        """Load all PDF files in a directory."""
        root = Path(directory).resolve()
        if not root.exists() or not root.is_dir():
            raise NotADirectoryError(f"Directory not found: {root}")
        pattern = "**/*.pdf" if recursive else "*.pdf"
        docs: list[LoadedDocument] = []
        for pdf_file in sorted(root.glob(pattern)):
            docs.extend(self.load(pdf_file, granularity=granularity))
        return docs

    def _parse_page(
        self,
        *,
        page: fitz.Page,
        page_number: int,
        total_pages: int,
        file_path: Path,
        doc_title: str,
        section_state: dict[str, str | None],
    ) -> LoadedDocument | None:
        if not page.get_text("text").strip():
            return None

        # Only run table detection on pages that contain vector grid/border drawings
        table_regions: list[tuple[float, float, float, float]] = []
        table_markdowns: list[tuple[float, str]] = []
        if self.extract_tables and len(page.get_drawings()) >= 4:
            table_regions, table_markdowns = self._extract_tables(page)

        lines = self._extract_sorted_lines(page, table_regions)
        is_toc = self._is_toc_page(lines)
        content = self._build_page_text(lines, table_markdowns, is_toc, section_state)

        return LoadedDocument(
            content=content,
            metadata={
                "source": str(file_path),
                "file_name": file_path.name,
                "title": doc_title,
                "page": page_number,
                "page_number": page_number,
                "total_pages": total_pages,
                "is_toc": is_toc,
                "has_tables": bool(table_markdowns),
                **self._section_metadata(section_state),
            },
        )

    def _extract_tables(
        self, page: fitz.Page
    ) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, str]]]:
        regions: list[tuple[float, float, float, float]] = []
        markdowns: list[tuple[float, str]] = []

        for table in getattr(page.find_tables(), "tables", []):
            rows = self._clean_table_rows(table.extract())
            if not self._is_genuine_table(rows):
                continue
            md = self._rows_to_markdown(rows)
            if md:
                bbox = tuple(table.bbox)
                regions.append(bbox)
                markdowns.append((bbox[1], md))
        return regions, markdowns

    @staticmethod
    def _clean_table_rows(raw_rows: list[list[str | None]]) -> list[list[str]]:
        if not raw_rows:
            return []
        max_cols = max((len(r) for r in raw_rows), default=0)
        norm_rows = []
        for row in raw_rows:
            cells = [
                re.sub(r"\s+", " ", (cell or "").strip())
                for cell in (list(row) + [None] * (max_cols - len(row)))
            ]
            if any(cells):
                norm_rows.append(cells)

        if not norm_rows:
            return []

        keep_cols = [c for c in range(max_cols) if any(row[c] for row in norm_rows)]
        compacted = [[row[c] for c in keep_cols] for row in norm_rows]

        counts = [sum(1 for c in row if c) for row in compacted]
        if compacted and len(set(counts)) == 1 and 2 <= counts[0] < len(compacted[0]):
            compacted = [[c for c in row if c] for row in compacted]
        return compacted

    @staticmethod
    def _is_genuine_table(rows: list[list[str]]) -> bool:
        if len(rows) < 2 or not (2 <= len(rows[0]) <= 12):
            return False
        cells = [c for row in rows for c in row if c]
        if not cells:
            return False
        if (sum(len(c) for c in cells) / len(cells)) > 55:
            return False
        if (sum(len(c.split()) for c in cells) / len(cells)) > 6.0:
            return False
        multi_cell_rows = sum(1 for row in rows if sum(1 for c in row if c) >= 2)
        if multi_cell_rows < max(2, int(len(rows) * 0.8)):
            return False
        col0 = [row[0] for row in rows if row[0]]
        if col0 and (sum(1 for c in col0 if c[0].islower()) / len(col0)) >= 0.4:
            return False
        return True

    @staticmethod
    def _rows_to_markdown(rows: list[list[str]]) -> str:
        header, data_rows = rows[0], rows[1:]
        if (
            len(rows) >= 3
            and all(len(c.split()) <= 2 for c in rows[0] + rows[1] if c)
            and not any(re.search(r"\d", c) for c in rows[0] + rows[1])
        ):
            header = [
                " ".join(p for p in (rows[0][i], rows[1][i]) if p).strip()
                for i in range(len(rows[0]))
            ]
            data_rows = rows[2:]
        if not data_rows:
            return ""
        fmt = lambda r: "| " + " | ".join(c.replace("|", "\\|") for c in r) + " |"
        sep = "| " + " | ".join("---" for _ in header) + " |"
        return "\n".join([fmt(header), sep, *(fmt(r) for r in data_rows)])

    def _extract_sorted_lines(
        self,
        page: fitz.Page,
        table_regions: list[tuple[float, float, float, float]],
    ) -> list[dict[str, Any]]:
        lines: list[dict[str, Any]] = []
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                bbox = tuple(line["bbox"])
                if self._inside_any_bbox(bbox, table_regions):
                    continue
                spans = line.get("spans", [])
                text = self._normalize_line("".join(s.get("text", "") for s in spans))
                if not text:
                    continue
                lines.append(
                    {
                        "x0": bbox[0],
                        "y0": bbox[1],
                        "x1": bbox[2],
                        "text": text,
                        "size": max((float(s.get("size", 12.0)) for s in spans), default=12.0),
                        "is_bold": any(bool(int(s.get("flags", 0)) & 16) for s in spans),
                    }
                )

        lines.sort(key=lambda item: (round(item["y0"] / 3.0), item["x0"]))
        return self._merge_same_row_fragments(lines)

    @staticmethod
    def _merge_same_row_fragments(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not lines:
            return []
        merged = [dict(lines[0])]
        for cur in lines[1:]:
            prev = merged[-1]
            if abs(cur["y0"] - prev["y0"]) <= 3.5 and -5.0 <= (cur["x0"] - prev["x1"]) <= 80.0:
                sep = " " if not prev["text"].endswith((" ", "-", "/")) else ""
                prev["text"] = f"{prev['text']}{sep}{cur['text']}".strip()
                prev["x1"] = max(prev["x1"], cur["x1"])
                prev["size"] = max(prev["size"], cur["size"])
                prev["is_bold"] = prev["is_bold"] or cur["is_bold"]
            else:
                merged.append(dict(cur))
        return merged

    def _build_page_text(
        self,
        lines: list[dict[str, Any]],
        table_markdowns: list[tuple[float, str]],
        is_toc: bool,
        section_state: dict[str, str | None],
    ) -> str:
        items: list[tuple[float, str, bool]] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            text = line["text"]
            if any(p.match(text) for p in _NOISE_PATTERNS):
                i += 1
                continue

            if (
                not is_toc
                and line["size"] >= 14.0
                and _PURE_NUM_RE.match(text)
                and i + 1 < len(lines)
                and lines[i + 1]["size"] >= 14.0
            ):
                text = f"{text} {lines[i + 1]['text']}"
                i += 1

            if not is_toc:
                heading = self._detect_heading(text, line["size"], line["is_bold"])
                if heading is not None:
                    level, number, title = heading
                    self._update_section_state(section_state, level, number, title)
                    items.append((line["y0"], f"{'#' * level} {number} {title}", True))
                    i += 1
                    continue

            if _BULLET_RE.match(text):
                items.append((line["y0"], _BULLET_RE.sub("- ", text, count=1), True))
            else:
                items.append((line["y0"], text, False))
            i += 1

        for table_y, md in table_markdowns:
            items.append((table_y, md, True))
        items.sort(key=lambda item: item[0])

        paragraphs: list[str] = []
        buf: list[str] = []

        def flush() -> None:
            if buf:
                paragraphs.append(" ".join(buf))
                buf.clear()

        for _, text, is_structural in items:
            if is_structural:
                flush()
                paragraphs.append(text)
            else:
                if buf and buf[-1].endswith("-") and not buf[-1].endswith(" -"):
                    buf[-1] = buf[-1][:-1] + text
                else:
                    buf.append(text)
                    if text.endswith((".", "!", "?", ":")) and len(text) < 72:
                        flush()
        flush()
        return "\n\n".join(p for p in paragraphs if p)

    @staticmethod
    def _detect_heading(
        text: str, font_size: float, is_bold: bool
    ) -> tuple[int, str, str] | None:
        match = _SECTION_HEADING_RE.match(text)
        if not match:
            return None
        number, title = match.group(1), match.group(2).strip()
        if title.endswith(".") and len(title) > 65:
            return None
        depth = number.count(".") + 1
        if depth == 1 and font_size >= 14.0:
            return (1, number, title)
        if depth == 2 and (font_size >= 12.5 or is_bold):
            return (2, number, title)
        if depth == 3 and (font_size >= 11.5 and is_bold):
            return (3, number, title)
        return None

    @staticmethod
    def _update_section_state(
        state: dict[str, str | None], level: int, number: str, title: str
    ) -> None:
        if level == 1:
            state.update(
                section_number=number,
                section_title=title,
                subsection_number=None,
                subsection_title=None,
                subsubsection_number=None,
                subsubsection_title=None,
            )
        elif level == 2:
            state.update(
                subsection_number=number,
                subsection_title=title,
                subsubsection_number=None,
                subsubsection_title=None,
            )
        elif level == 3:
            state.update(subsubsection_number=number, subsubsection_title=title)

    @staticmethod
    def _section_metadata(state: dict[str, str | None]) -> dict[str, Any]:
        parts = [
            f"{state[num]} {state[title]}"
            for num, title in (
                ("section_number", "section_title"),
                ("subsection_number", "subsection_title"),
                ("subsubsection_number", "subsubsection_title"),
            )
            if state[num] and state[title]
        ]
        return {**state, "section_path": " > ".join(parts) if parts else None}

    def _group_by_section(self, pages: list[LoadedDocument]) -> list[LoadedDocument]:
        if not pages:
            return []
        heading_re = re.compile(r"^(#{1,3})\s+(\d+(?:\.\d+){0,2})\s+(.+)$")
        grouped: list[LoadedDocument] = []
        state: dict[str, str | None] = {
            "section_number": None,
            "section_title": None,
            "subsection_number": None,
            "subsection_title": None,
            "subsubsection_number": None,
            "subsubsection_title": None,
        }
        base_meta = {
            k: pages[0].metadata.get(k)
            for k in ("source", "file_name", "title", "total_pages")
        }
        base_meta["is_toc"] = False

        blocks: list[str] = []
        page_nums: list[int] = []
        has_tables = False

        def flush() -> None:
            nonlocal has_tables
            if not blocks:
                return
            unique_pages = sorted(set(page_nums))
            grouped.append(
                LoadedDocument(
                    content="\n\n".join(blocks),
                    metadata={
                        **base_meta,
                        **self._section_metadata(state),
                        "page_start": unique_pages[0],
                        "page_end": unique_pages[-1],
                        "page_numbers": unique_pages,
                        "has_tables": has_tables,
                    },
                )
            )
            blocks.clear()
            page_nums.clear()
            has_tables = False

        for page in pages:
            page_num = int(page.metadata.get("page_number", 0))
            page_has_table = bool(page.metadata.get("has_tables"))
            for part in page.content.split("\n\n"):
                chunk = part.strip()
                if not chunk:
                    continue
                if match := heading_re.match(chunk):
                    flush()
                    self._update_section_state(
                        state, len(match.group(1)), match.group(2), match.group(3).strip()
                    )
                blocks.append(chunk)
                if page_num:
                    page_nums.append(page_num)
                if page_has_table and "|" in chunk and "---" in chunk:
                    has_tables = True
        flush()
        return grouped

    @staticmethod
    def _is_toc_page(lines: list[dict[str, Any]]) -> bool:
        texts = [line["text"] for line in lines if line["text"]]
        if not texts:
            return False
        if any(t.lower() == "table of contents" for t in texts[:8]):
            return True
        toc_matches = sum(1 for t in texts if _TOC_LINE_RE.match(t))
        return toc_matches >= 4 and (toc_matches / len(texts)) >= 0.25

    @staticmethod
    def _normalize_line(text: str) -> str:
        return re.sub(r"\s+", " ", text.replace("\u00a0", " ")).strip()

    @staticmethod
    def _inside_any_bbox(
        bbox: tuple[float, float, float, float],
        regions: list[tuple[float, float, float, float]],
    ) -> bool:
        if not regions:
            return False
        cx, cy = (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0
        return any(r[0] - 2 <= cx <= r[2] + 2 and r[1] - 2 <= cy <= r[3] + 2 for r in regions)


def clean_text(text: str) -> str:
    """Normalize whitespace and strip known running header/footer noise."""
    cleaned = [
        line
        for raw in text.splitlines()
        if (line := re.sub(r"\s+", " ", raw.replace("\u00a0", " ")).strip())
        and not any(p.match(line) for p in _NOISE_PATTERNS)
    ]
    return "\n".join(cleaned)


def load_pdf(
    pdf_path: str | Path,
    *,
    granularity: Literal["page", "section"] = "page",
    skip_toc: bool = True,
    as_langchain: bool = False,
) -> list[LoadedDocument] | list[LangChainDocument]:
    """Read a PDF and return cleaned page or section documents."""
    docs = PDFLoader(skip_toc=skip_toc).load(pdf_path, granularity=granularity)
    return [d.to_langchain_document() for d in docs] if as_langchain else docs


def load_directory(
    directory: str | Path,
    *,
    granularity: Literal["page", "section"] = "page",
    skip_toc: bool = True,
    as_langchain: bool = False,
) -> list[LoadedDocument] | list[LangChainDocument]:
    """Read all PDFs in a directory and return cleaned documents."""
    docs = PDFLoader(skip_toc=skip_toc).load_directory(directory, granularity=granularity)
    return [d.to_langchain_document() for d in docs] if as_langchain else docs


if __name__ == "__main__":
    sample_pdf = Path(__file__).resolve().parents[2] / "data" / "HR_RAG.pdf"
    docs = load_pdf(sample_pdf, granularity="page")
    print(f"Loaded {len(docs)} cleaned pages from {sample_pdf.name}")
    for doc in docs[:3]:
        print(f"\n--- Page {doc.metadata['page_number']} | {doc.metadata.get('section_path')} ---")
        print(doc.content[:350])
