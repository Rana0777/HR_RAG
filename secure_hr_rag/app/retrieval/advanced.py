"""Phase 6 advanced retrieval: Query Processing -> Semantic + BM25 -> RRF -> Reranking."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from app.ingestion.pdf_loader import LoadedDocument
from app.retrieval.retriever import HRRetriever, RetrievedChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "get",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "many",
        "much",
        "of",
        "on",
        "or",
        "the",
        "their",
        "there",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)

_HR_SYNONYMS: dict[str, tuple[str, ...]] = {
    "pto": ("paid", "time", "off", "vacation", "leave"),
    "wfh": ("work", "from", "home", "remote"),
    "fmla": ("family", "medical", "leave"),
    "hipaa": ("health", "insurance", "portability", "confidentiality"),
    "ada": ("americans", "disabilities", "accommodation"),
    "dsp": ("direct", "support", "professional"),
    "flsa": ("fair", "labor", "standards", "overtime"),
}

DEFAULT_JINA_RERANK_MODEL = "jina-reranker-v2-base-multilingual"
DEFAULT_JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"


def _tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        filtered = [t for t in tokens if t not in _STOPWORDS]
        return filtered or tokens
    return tokens


def _chunk_key(chunk: RetrievedChunk) -> str:
    """Stable deduplication key across semantic and BM25 result lists."""
    if chunk_id := chunk.metadata.get("chunk_id"):
        return str(chunk_id)
    digest = hashlib.sha1(chunk.content.strip().encode("utf-8")).hexdigest()
    return digest


def _resolve_jina_api_key(explicit_key: str | None = None) -> str | None:
    if explicit_key:
        return explicit_key
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)
    key = os.getenv("JINA_API_KEY", "").strip()
    return key or None


class ProcessedQuery(BaseModel):
    """Normalized and expanded representations of a user query."""

    original: str
    normalized: str
    semantic_query: str
    bm25_tokens: list[str] = Field(default_factory=list)


class QueryProcessor:
    """Normalizes queries and expands HR acronyms for semantic + BM25 retrieval."""

    def process(self, query: str) -> ProcessedQuery:
        cleaned = re.sub(r"\s+", " ", query).strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")

        base_tokens = _tokenize(cleaned, remove_stopwords=True)
        expanded_terms: list[str] = []
        for token in base_tokens:
            expanded_terms.extend(_HR_SYNONYMS.get(token, ()))

        # Deduplicate while preserving order
        bm25_tokens = list(dict.fromkeys([*base_tokens, *expanded_terms]))
        expansion_suffix = " ".join(
            term for term in expanded_terms if term not in base_tokens
        )
        semantic_query = f"{cleaned} ({expansion_suffix})" if expansion_suffix else cleaned

        return ProcessedQuery(
            original=query,
            normalized=cleaned,
            semantic_query=semantic_query,
            bm25_tokens=bm25_tokens,
        )


class BM25Retriever:
    """Keyword/lexical retriever using ``rank_bm25`` or an Okapi BM25 fallback."""

    def __init__(self, documents: Sequence[LoadedDocument]) -> None:
        self._documents = list(documents)
        self._corpus_tokens = [
            _tokenize(f"{doc.metadata.get('section_path') or ''} {doc.content}")
            for doc in self._documents
        ]
        self._bm25 = self._build_bm25_index(self._corpus_tokens)

        # Precompute stats for pure-Python Okapi BM25 fallback
        self._doc_freqs: Counter[str] = Counter()
        for tokens in self._corpus_tokens:
            self._doc_freqs.update(set(tokens))
        self._avgdl = (
            sum(len(t) for t in self._corpus_tokens) / len(self._corpus_tokens)
            if self._corpus_tokens
            else 0.0
        )

    @staticmethod
    def _build_bm25_index(corpus_tokens: list[list[str]]) -> Any:
        if not corpus_tokens:
            return None
        try:
            from rank_bm25 import BM25Okapi

            return BM25Okapi(corpus_tokens)
        except ImportError:
            return None

    def search(self, query_tokens: Sequence[str], *, k: int = 10) -> list[RetrievedChunk]:
        """Return top-``k`` chunks ranked by BM25 score."""
        if not self._documents or not query_tokens or k <= 0:
            return []

        if self._bm25 is not None:
            scores = [float(s) for s in self._bm25.get_scores(list(query_tokens))]
        else:
            scores = self._score_okapi_fallback(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )[: min(k, len(scores))]

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            if scores[idx] <= 0.0:
                continue
            doc = self._documents[idx]
            results.append(
                RetrievedChunk(
                    content=doc.content,
                    score=scores[idx],
                    metadata=dict(doc.metadata),
                )
            )
        return results

    def _score_okapi_fallback(
        self, query_tokens: Sequence[str], *, k1: float = 1.5, b: float = 0.75
    ) -> list[float]:
        n_docs = len(self._corpus_tokens)
        avgdl = self._avgdl or 1.0
        scores: list[float] = []

        for tokens in self._corpus_tokens:
            tf = Counter(tokens)
            dl = len(tokens)
            score = 0.0
            for term in query_tokens:
                df = self._doc_freqs.get(term, 0)
                if df == 0 or term not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                freq = tf[term]
                denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            scores.append(score)
        return scores


def reciprocal_rank_fusion(
    ranked_lists: dict[str, Sequence[RetrievedChunk]],
    *,
    weights: dict[str, float] | None = None,
    rrf_k: int = 60,
    top_n: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF)."""
    fused_scores: dict[str, float] = {}
    best_chunk: dict[str, RetrievedChunk] = {}
    rank_provenance: dict[str, dict[str, int]] = {}

    for source_name, chunks in ranked_lists.items():
        weight = (weights or {}).get(source_name, 1.0)
        for rank_idx, chunk in enumerate(chunks, start=1):
            key = _chunk_key(chunk)
            fused_scores[key] = fused_scores.get(key, 0.0) + (weight / (rrf_k + rank_idx))
            if key not in best_chunk:
                best_chunk[key] = chunk
                rank_provenance[key] = {}
            rank_provenance[key][f"{source_name}_rank"] = rank_idx

    ordered_keys = sorted(fused_scores, key=lambda k: fused_scores[k], reverse=True)
    if top_n is not None:
        ordered_keys = ordered_keys[:top_n]

    fused_results: list[RetrievedChunk] = []
    for key in ordered_keys:
        chunk = best_chunk[key]
        meta = dict(chunk.metadata)
        meta["rrf_score"] = round(fused_scores[key], 6)
        meta.update(rank_provenance[key])
        fused_results.append(
            RetrievedChunk(
                content=chunk.content,
                score=fused_scores[key],
                metadata=meta,
            )
        )
    return fused_results


class JinaReranker:
    """Reranks fused candidates using Jina Rerank API with a local lexical fallback."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_JINA_RERANK_MODEL,
        api_key: str | None = None,
        timeout: float = 10.0,
        rerank_fn: Callable[[str, Sequence[RetrievedChunk], int], list[RetrievedChunk]]
        | None = None,
    ) -> None:
        self.model = model
        self.api_key = _resolve_jina_api_key(api_key)
        self.timeout = timeout
        self._custom_rerank_fn = rerank_fn

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_n: int = 4,
    ) -> list[RetrievedChunk]:
        """Score and return the top-``n`` most relevant candidate chunks."""
        if not candidates or top_n <= 0:
            return []

        if self._custom_rerank_fn is not None:
            return self._custom_rerank_fn(query, candidates, top_n)[:top_n]

        if self.api_key:
            try:
                return self._rerank_with_jina(query, candidates, top_n=top_n)
            except Exception as exc:
                logger.warning("Jina rerank failed, falling back to local reranker: %s", exc)

        return self._rerank_local(query, candidates, top_n=top_n)

    def _rerank_with_jina(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]:
        payload = {
            "model": self.model,
            "query": query,
            "top_n": min(top_n, len(candidates)),
            "documents": [chunk.content for chunk in candidates],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response = httpx.post(
            DEFAULT_JINA_RERANK_URL,
            json=payload,
            headers=headers,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()

        reranked: list[RetrievedChunk] = []
        for item in data.get("results", []):
            idx = int(item["index"])
            score = float(item["relevance_score"])
            chunk = candidates[idx]
            meta = dict(chunk.metadata)
            meta["rerank_score"] = round(score, 6)
            meta["reranker"] = self.model
            reranked.append(
                RetrievedChunk(content=chunk.content, score=score, metadata=meta)
            )
        return reranked[:top_n]

    @staticmethod
    def _rerank_local(
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]:
        """Deterministic cross-signal fallback boosting exact phrases and section matches."""
        query_lower = query.lower().strip()
        query_tokens = set(_tokenize(query, remove_stopwords=True))
        max_rrf = max((c.score for c in candidates), default=1.0) or 1.0

        scored: list[tuple[float, RetrievedChunk]] = []
        for chunk in candidates:
            text_lower = chunk.content.lower()
            section_lower = str(chunk.metadata.get("section_path") or "").lower()
            doc_tokens = set(_tokenize(f"{section_lower} {text_lower}", remove_stopwords=True))

            coverage = (len(query_tokens & doc_tokens) / len(query_tokens)) if query_tokens else 0.0
            phrase_bonus = 0.25 if query_lower and query_lower in text_lower else 0.0
            section_bonus = (
                0.15
                if query_tokens and (query_tokens & set(_tokenize(section_lower)))
                else 0.0
            )
            rrf_norm = chunk.score / max_rrf

            final_score = (0.45 * rrf_norm) + (0.40 * coverage) + phrase_bonus + section_bonus
            meta = dict(chunk.metadata)
            meta["rerank_score"] = round(final_score, 6)
            meta["reranker"] = "local-lexical-fallback"
            scored.append(
                (final_score, RetrievedChunk(content=chunk.content, score=final_score, metadata=meta))
            )

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored[:top_n]]


class AdvancedRetrieverConfig(BaseModel):
    """Configuration for Phase 6 hybrid retrieval + RRF + reranking."""

    top_k: int = Field(default=4, gt=0)
    candidate_k: int = Field(default=12, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    semantic_weight: float = Field(default=1.0, ge=0.0)
    bm25_weight: float = Field(default=1.0, ge=0.0)
    enable_rerank: bool = True


class AdvancedRetriever:
    """Hybrid retriever: Query Processing -> Semantic + BM25 -> RRF -> Reranking."""

    def __init__(
        self,
        semantic_retriever: HRRetriever | None = None,
        *,
        bm25_retriever: BM25Retriever | None = None,
        query_processor: QueryProcessor | None = None,
        reranker: JinaReranker | None = None,
        config: AdvancedRetrieverConfig | None = None,
    ) -> None:
        self.semantic_retriever = semantic_retriever or HRRetriever()
        self._bm25_retriever = bm25_retriever
        self.query_processor = query_processor or QueryProcessor()
        self.reranker = reranker or JinaReranker()
        self.config = config or AdvancedRetrieverConfig()

    def _get_bm25_retriever(self) -> BM25Retriever:
        if self._bm25_retriever is None:
            docs = self.semantic_retriever._get_store().get_all_documents()
            self._bm25_retriever = BM25Retriever(docs)
        return self._bm25_retriever

    def retrieve(self, query: str, *, k: int | None = None) -> list[RetrievedChunk]:
        """Run full Phase 6 retrieval pipeline and return top-``k`` chunks."""
        top_k = k or self.config.top_k
        candidate_k = max(self.config.candidate_k, top_k * 2)

        processed = self.query_processor.process(query)

        semantic_hits = self.semantic_retriever.retrieve(
            processed.semantic_query, k=candidate_k
        )
        bm25_hits = self._get_bm25_retriever().search(
            processed.bm25_tokens, k=candidate_k
        )

        fused = reciprocal_rank_fusion(
            {"semantic": semantic_hits, "bm25": bm25_hits},
            weights={
                "semantic": self.config.semantic_weight,
                "bm25": self.config.bm25_weight,
            },
            rrf_k=self.config.rrf_k,
            top_n=candidate_k,
        )
        if not fused:
            return []

        if self.config.enable_rerank:
            return self.reranker.rerank(processed.normalized, fused, top_n=top_k)
        return fused[:top_k]
