"""Basic RAG pipeline connecting FAISS retrieval, prompt templates, and OpenAI LLM."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.ingestion.embeddings import _resolve_openai_api_key
from app.monitoring.langsmith_config import configure_langsmith
from app.rag.prompts import build_rag_prompt, format_context, render_messages
from app.security.access_control import Role, filter_documents_for_role
from app.security.input_guard import check_question, is_greeting
from app.security.output_guard import UNSUPPORTED_ANSWER, guard_answer
from app.retrieval.advanced import AdvancedRetriever, AdvancedRetrieverConfig, QueryProcessor
from app.retrieval.retriever import HRRetriever, RetrievedChunk, RetrieverConfig

configure_langsmith()

DEFAULT_CHAT_MODEL = "gpt-4o-mini"


class RAGConfig(BaseModel):
    """Configuration for retrieval strategy, OpenAI chat model, and generation."""

    llm_model: str = Field(default=DEFAULT_CHAT_MODEL)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=600, gt=0)
    top_k: int = Field(default=4, gt=0)
    retrieval_mode: Literal["hybrid", "semantic"] = Field(default="hybrid")
    candidate_k: int = Field(default=12, gt=0)
    enable_rerank: bool = Field(default=True)
    openai_api_key: str | None = Field(default=None, repr=False)


class RAGSource(BaseModel):
    """Source citation returned alongside a generated answer."""

    chunk_id: str | None = None
    section_path: str | None = None
    page: str | None = None
    score: float
    semantic_rank: int | None = None
    bm25_rank: int | None = None
    reranker: str | None = None
    excerpt: str


class RAGResponse(BaseModel):
    """Structured answer produced by :class:`BasicRAGPipeline`."""

    question: str
    answer: str
    sources: list[RAGSource] = Field(default_factory=list)
    model: str
    retrieval_mode: str = "hybrid"


_GENERIC_QUERY_TERMS = {
    "about", "answer", "answers", "can", "could", "do", "does", "explain",
    "for", "give", "help", "hr", "i", "information", "is", "know", "me",
    "many", "much", "of", "please", "policy", "policies", "tell", "the",
    "what", "when", "where", "which", "who", "why", "would", "you", "your",
}


def _has_relevant_context(question: str, chunks: list[RetrievedChunk]) -> bool:
    """Require at least one specific query term to appear in retrieved policy text."""
    query_terms = set(QueryProcessor().process(question).bm25_tokens) - _GENERIC_QUERY_TERMS
    if not query_terms:
        return False
    for chunk in chunks:
        document_terms = set(QueryProcessor().process(chunk.content).bm25_tokens)
        if query_terms.intersection(document_terms):
            return True
    return False


class BasicRAGPipeline:
    """Connects retrieval (Hybrid+RRF+Rerank or Semantic) with LangChain & OpenAI."""

    def __init__(
        self,
        retriever: HRRetriever | AdvancedRetriever | None = None,
        config: RAGConfig | None = None,
        *,
        llm: Any = None,
        llm_fn: Callable[[str, str], str] | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        if retriever is not None:
            self.retriever = retriever
        else:
            semantic = HRRetriever(
                RetrieverConfig(
                    top_k=self.config.candidate_k
                    if self.config.retrieval_mode == "hybrid"
                    else self.config.top_k,
                    openai_api_key=self.config.openai_api_key,
                )
            )
            if self.config.retrieval_mode == "hybrid":
                self.retriever = AdvancedRetriever(
                    semantic_retriever=semantic,
                    config=AdvancedRetrieverConfig(
                        top_k=self.config.top_k,
                        candidate_k=self.config.candidate_k,
                        enable_rerank=self.config.enable_rerank,
                    ),
                )
            else:
                self.retriever = semantic
        self._llm = llm
        self._llm_fn = llm_fn
        self._openai_client: Any = None

    def _get_chat_llm(self) -> Any:
        """Instantiate LangChain ``ChatOpenAI`` lazily."""
        if self._llm is not None:
            return self._llm

        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise ImportError(
                "langchain-openai is required for ChatOpenAI. "
                "Install it with: pip install langchain-openai"
            ) from exc

        api_key = _resolve_openai_api_key(self.config.openai_api_key)
        self._llm = ChatOpenAI(
            model=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            api_key=api_key,
        )
        return self._llm

    def answer(
        self, question: str, *, k: int | None = None, role: Role | str = Role.EMPLOYEE
    ) -> RAGResponse:
        """Retrieve relevant HR chunks and generate a grounded answer."""
        decision = check_question(question)
        if not decision.allowed:
            raise ValueError(decision.reason)
        cleaned_question = decision.sanitized_input

        active_mode = (
            "hybrid" if isinstance(self.retriever, AdvancedRetriever) else "semantic"
        )
        if is_greeting(cleaned_question):
            return RAGResponse(
                question=cleaned_question,
                answer=(
                    "Hello! I'm the HR RAG policy chatbot built by Yuvraj Singh. "
                    "I can help answer questions based on the HR handbook."
                ),
                sources=[],
                model=self.config.llm_model,
                retrieval_mode=active_mode,
            )

        chunks = self.retriever.retrieve(cleaned_question, k=k or self.config.top_k)
        chunks = filter_documents_for_role(chunks, role)
        if not chunks or not _has_relevant_context(cleaned_question, chunks):
            return RAGResponse(
                question=cleaned_question,
                answer=UNSUPPORTED_ANSWER,
                sources=[],
                model=self.config.llm_model,
                retrieval_mode=active_mode,
            )

        context = format_context(chunks)
        answer_text = guard_answer(self._generate(cleaned_question, context), chunks)
        return RAGResponse(
            question=cleaned_question,
            answer=answer_text,
            sources=[self._to_source(chunk) for chunk in chunks],
            model=self.config.llm_model,
            retrieval_mode=active_mode,
        )

    def _generate(self, question: str, context: str) -> str:
        """Generate an answer via injected function, LangChain LCEL, or OpenAI SDK."""
        if self._llm_fn is not None:
            return self._llm_fn(question, context).strip()

        try:
            from langchain_core.output_parsers import StrOutputParser

            prompt = build_rag_prompt()
            llm = self._get_chat_llm()
            chain = prompt | llm | StrOutputParser()
            return str(chain.invoke({"context": context, "question": question})).strip()
        except ImportError:
            return self._generate_with_openai_sdk(question, context)

    def _generate_with_openai_sdk(self, question: str, context: str) -> str:
        """Direct OpenAI chat completion fallback when LangChain isn't installed."""
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "Install langchain-openai or openai to run LLM generation: "
                "pip install langchain-openai openai"
            ) from exc

        if self._openai_client is None:
            api_key = _resolve_openai_api_key(self.config.openai_api_key)
            self._openai_client = OpenAI(api_key=api_key)

        messages = render_messages(question, context)
        response = self._openai_client.chat.completions.create(
            model=self.config.llm_model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return (response.choices[0].message.content or "").strip()


    @staticmethod
    def _to_source(chunk: RetrievedChunk) -> RAGSource:
        excerpt = chunk.content[:220].replace("\n", " ").strip()
        if len(chunk.content) > 220:
            excerpt += "..."
        return RAGSource(
            chunk_id=chunk.metadata.get("chunk_id"),
            section_path=chunk.metadata.get("section_path"),
            page=chunk.page_label,
            score=chunk.score,
            semantic_rank=chunk.metadata.get("semantic_rank"),
            bm25_rank=chunk.metadata.get("bm25_rank"),
            reranker=chunk.metadata.get("reranker"),
            excerpt=excerpt,
        )


def ask_hr(
    question: str,
    *,
    vector_store_dir: str | Path | None = None,
    top_k: int = 4,
    llm_model: str = DEFAULT_CHAT_MODEL,
    retrieval_mode: Literal["hybrid", "semantic"] = "hybrid",
    enable_rerank: bool = True,
) -> RAGResponse:
    """Convenience helper to query the saved HR vector store and answer with OpenAI."""
    candidate_k = max(12, top_k * 3) if retrieval_mode == "hybrid" else top_k
    retriever_cfg = (
        RetrieverConfig(vector_store_dir=Path(vector_store_dir), top_k=candidate_k)
        if vector_store_dir is not None
        else RetrieverConfig(top_k=candidate_k)
    )
    semantic_retriever = HRRetriever(retriever_cfg)
    retriever: HRRetriever | AdvancedRetriever = (
        AdvancedRetriever(
            semantic_retriever=semantic_retriever,
            config=AdvancedRetrieverConfig(
                top_k=top_k,
                candidate_k=candidate_k,
                enable_rerank=enable_rerank,
            ),
        )
        if retrieval_mode == "hybrid"
        else semantic_retriever
    )
    pipeline = BasicRAGPipeline(
        retriever=retriever,
        config=RAGConfig(
            llm_model=llm_model,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
            candidate_k=candidate_k,
            enable_rerank=enable_rerank,
        ),
    )
    return pipeline.answer(question)


def _print_response(result: RAGResponse) -> None:
    """Print an answer and its source citations cleanly to the terminal."""
    print(f"\nAnswer [{result.retrieval_mode}]:\n{result.answer}\n")
    if result.sources:
        print("Sources:")
        for src in result.sources:
            ranks = []
            if src.semantic_rank is not None:
                ranks.append(f"vec#{src.semantic_rank}")
            if src.bm25_rank is not None:
                ranks.append(f"bm25#{src.bm25_rank}")
            rank_info = f" [{', '.join(ranks)}]" if ranks else ""
            print(
                f"- {src.section_path or 'HR Handbook'} "
                f"(p. {src.page or '?'}) | score={src.score:.4f}{rank_info}"
            )
    print("-" * 60)


def run_terminal_chat(pipeline: BasicRAGPipeline | None = None) -> None:
    """Run an interactive question-answer loop in the terminal."""
    active_pipeline = pipeline or BasicRAGPipeline()
    print("Secure HR RAG Terminal Q&A (type 'exit' or 'quit' to stop)")
    print("-" * 60)

    while True:
        try:
            question = input("\nAsk a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting HR RAG Q&A.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Exiting HR RAG Q&A.")
            break

        try:
            result = active_pipeline.answer(question)
            _print_response(result)
        except Exception as exc:
            print(f"\nError: {exc}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cli_question = " ".join(sys.argv[1:]).strip()
        _print_response(ask_hr(cli_question))
    else:
        run_terminal_chat()
