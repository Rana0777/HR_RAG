"""Token-aware recursive text chunking for HR RAG documents.

Uses ``langchain_text_splitters.RecursiveCharacterTextSplitter`` with a
500-token chunk size and 50-token overlap by default, while remaining usable
even in environments where ``langchain-text-splitters`` or cached ``tiktoken``
encodings are not yet installed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, model_validator

from app.ingestion.pdf_loader import LoadedDocument

if TYPE_CHECKING:
    from langchain_core.documents import Document as LangChainDocument

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_ENCODING = "cl100k_base"
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

_FALLBACK_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def build_token_counter(encoding_name: str = DEFAULT_ENCODING) -> Callable[[str], int]:
    """Return a token counting function using ``tiktoken`` with an offline fallback."""
    try:
        import tiktoken

        encoder = tiktoken.get_encoding(encoding_name)
        return lambda text: len(encoder.encode(text))
    except Exception:
        # Offline/uncached fallback approximates BPE word/punctuation tokens
        return lambda text: len(_FALLBACK_TOKEN_RE.findall(text))


class ChunkingConfig(BaseModel):
    """Configuration for token-based recursive chunking."""

    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, gt=0)
    chunk_overlap: int = Field(default=DEFAULT_CHUNK_OVERLAP, ge=0)
    encoding_name: str = Field(default=DEFAULT_ENCODING)
    separators: list[str] = Field(default_factory=lambda: list(DEFAULT_SEPARATORS))

    @model_validator(mode="after")
    def _validate_overlap(self) -> ChunkingConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})."
            )
        return self


class _FallbackRecursiveSplitter:
    """Lightweight RecursiveCharacterTextSplitter compatible fallback."""

    def __init__(
        self,
        *,
        chunk_size: int,
        chunk_overlap: int,
        length_function: Callable[[str], int],
        separators: list[str],
    ) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._length_fn = length_function
        self._separators = separators

    def split_text(self, text: str) -> list[str]:
        return self._split_recursive(text, self._separators)

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        text = text.strip()
        if not text:
            return []
        if self._length_fn(text) <= self._chunk_size:
            return [text]

        separator = separators[-1]
        next_separators: list[str] = []
        for idx, sep in enumerate(separators):
            if sep == "" or sep in text:
                separator = sep
                next_separators = separators[idx + 1 :]
                break

        splits = list(text) if separator == "" else text.split(separator)
        good_splits: list[str] = []
        final_chunks: list[str] = []

        for piece in splits:
            if not piece:
                continue
            if self._length_fn(piece) <= self._chunk_size:
                good_splits.append(piece)
            else:
                if good_splits:
                    final_chunks.extend(self._merge_splits(good_splits, separator))
                    good_splits.clear()
                if next_separators:
                    final_chunks.extend(self._split_recursive(piece, next_separators))
                else:
                    final_chunks.append(piece)

        if good_splits:
            final_chunks.extend(self._merge_splits(good_splits, separator))

        return final_chunks

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []

        for part in splits:
            candidate = separator.join([*current, part]) if current else part
            if current and self._length_fn(candidate) > self._chunk_size:
                joined = separator.join(current).strip()
                if joined:
                    chunks.append(joined)
                while current and (
                    self._length_fn(separator.join(current)) > self._chunk_overlap
                    or self._length_fn(separator.join([*current, part])) > self._chunk_size
                ):
                    current.pop(0)
            current.append(part)

        if current:
            joined = separator.join(current).strip()
            if joined:
                chunks.append(joined)
        return chunks


class TextChunker:
    """Split documents or raw text into token-bounded chunks with overlap."""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()
        self._token_counter = build_token_counter(self.config.encoding_name)
        self._splitter = self._create_splitter()

    def _create_splitter(self) -> Any:
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            try:
                return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                    encoding_name=self.config.encoding_name,
                    chunk_size=self.config.chunk_size,
                    chunk_overlap=self.config.chunk_overlap,
                    separators=self.config.separators,
                )
            except Exception:
                return RecursiveCharacterTextSplitter(
                    chunk_size=self.config.chunk_size,
                    chunk_overlap=self.config.chunk_overlap,
                    length_function=self._token_counter,
                    separators=self.config.separators,
                )
        except ImportError:
            return _FallbackRecursiveSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                length_function=self._token_counter,
                separators=self.config.separators,
            )

    def count_tokens(self, text: str) -> int:
        """Count tokens in ``text`` using the configured tokenizer."""
        return self._token_counter(text)

    def split_text(self, text: str) -> list[str]:
        """Split a plain text string into overlapping chunks."""
        if not text or not text.strip():
            return []
        return [chunk.strip() for chunk in self._splitter.split_text(text) if chunk.strip()]

    def split_documents(
        self, documents: Iterable[LoadedDocument | Any]
    ) -> list[LoadedDocument]:
        """Split loaded documents into chunks while preserving provenance metadata."""
        chunks: list[LoadedDocument] = []
        global_index = 0

        for doc_idx, doc in enumerate(documents):
            content = getattr(doc, "page_content", None) or getattr(doc, "content", "")
            metadata = dict(getattr(doc, "metadata", {}) or {})
            source_name = Path(str(metadata.get("file_name") or metadata.get("source") or "doc")).stem

            split_texts = self.split_text(content)
            total_in_doc = len(split_texts)

            for local_idx, chunk_text in enumerate(split_texts):
                chunk_meta = {
                    **metadata,
                    "chunk_id": f"{source_name}_d{doc_idx}_c{global_index}",
                    "chunk_index": global_index,
                    "doc_chunk_index": local_idx,
                    "doc_total_chunks": total_in_doc,
                    "token_count": self.count_tokens(chunk_text),
                    "char_count": len(chunk_text),
                }
                chunks.append(LoadedDocument(content=chunk_text, metadata=chunk_meta))
                global_index += 1

        return chunks


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = DEFAULT_ENCODING,
) -> list[str]:
    """Convenience wrapper to split raw text into 500-token / 50-overlap chunks."""
    chunker = TextChunker(
        ChunkingConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name=encoding_name,
        )
    )
    return chunker.split_text(text)


def chunk_documents(
    documents: Sequence[LoadedDocument | Any],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = DEFAULT_ENCODING,
    as_langchain: bool = False,
) -> list[LoadedDocument] | list[LangChainDocument]:
    """Convenience wrapper to split loaded PDF documents into RAG chunks."""
    chunker = TextChunker(
        ChunkingConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name=encoding_name,
        )
    )
    chunks = chunker.split_documents(documents)
    if as_langchain:
        return [chunk.to_langchain_document() for chunk in chunks]
    return chunks


if __name__ == "__main__":
    from app.ingestion.pdf_loader import load_pdf

    sample_pdf = Path(__file__).resolve().parents[2] / "data" / "HR_RAG.pdf"
    docs = load_pdf(sample_pdf, granularity="section")
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=50)
    token_counts = [c.metadata["token_count"] for c in chunks]
    print(f"Loaded sections: {len(docs)} -> Total chunks: {len(chunks)}")
    if token_counts:
        print(
            f"Token stats | min={min(token_counts)}, "
            f"avg={sum(token_counts) // len(token_counts)}, max={max(token_counts)}"
        )
    for chunk in chunks[:3]:
        print(
            f"\n--- {chunk.metadata['chunk_id']} | "
            f"tokens={chunk.metadata['token_count']} | "
            f"section={chunk.metadata.get('section_path')} ---"
        )
        print(chunk.content[:300])
