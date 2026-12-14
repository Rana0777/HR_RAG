from app.rag.pipeline import BasicRAGPipeline
from app.orchestration.graph import build_rag_graph
from app.retrieval.retriever import RetrievedChunk
from langsmith import tracing_context


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, _question: str, *, k: int | None = None):
        return self.chunks[:k] if k else self.chunks


def test_rag_answer_uses_context_and_returns_citation():
    retriever = FakeRetriever([
        RetrievedChunk(
            content="PTO accrual is 160 hours.", score=1.0,
            metadata={"page_number": 38, "chunk_id": "pto"},
        )
    ])
    pipeline = BasicRAGPipeline(
        retriever=retriever,
        llm_fn=lambda _question, _context: "PTO accrual is 160 hours (Section 8.3, p. 38).",
    )

    response = pipeline.answer("How much PTO?")

    assert "160 hours" in response.answer
    assert len(response.sources) == 1
    assert response.sources[0].page == "38"


def test_rag_does_not_call_llm_when_nothing_is_retrieved():
    pipeline = BasicRAGPipeline(
        retriever=FakeRetriever([]),
        llm_fn=lambda _question, _context: (_ for _ in ()).throw(AssertionError("LLM called")),
    )
    response = pipeline.answer("How much PTO?")
    assert response.sources == []
    assert "don't know" in response.answer.lower()


def test_standalone_greeting_gets_intro_without_retrieval():
    class NoRetrieval:
        def retrieve(self, *_args, **_kwargs):
            raise AssertionError("Greetings should bypass retrieval")

    response = BasicRAGPipeline(retriever=NoRetrieval()).answer("hii")
    assert "built by Yuvraj Singh" in response.answer
    assert response.sources == []


def test_langgraph_preserves_greeting_response_without_citations():
    class NoRetrieval:
        def retrieve(self, *_args, **_kwargs):
            raise AssertionError("Greetings should bypass retrieval")

    with tracing_context(enabled=False):
        state = build_rag_graph(BasicRAGPipeline(retriever=NoRetrieval())).invoke(
            {"question": "hello", "role": "employee"}
        )
    assert "built by Yuvraj Singh" in state["answer"]
    assert state["security_status"]["stage"] == "complete"


def test_irrelevant_retrieval_is_discarded_without_calling_llm():
    chunk = RetrievedChunk(
        content="Paid time off accrues according to years of service.",
        score=0.9,
        metadata={"page_number": 38},
    )
    pipeline = BasicRAGPipeline(
        retriever=FakeRetriever([chunk]),
        llm_fn=lambda *_args: (_ for _ in ()).throw(AssertionError("LLM called")),
    )
    response = pipeline.answer("Who won the cricket match?")
    assert "don't know" in response.answer.lower()
    assert response.sources == []
