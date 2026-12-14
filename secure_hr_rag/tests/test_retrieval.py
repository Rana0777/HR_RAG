from app.ingestion.pdf_loader import LoadedDocument
from app.retrieval.advanced import BM25Retriever, reciprocal_rank_fusion
from app.retrieval.retriever import HRRetriever, RetrieverConfig, RetrievedChunk


def make_store():
    return [
        LoadedDocument(
            content="PTO accrual is 160 hours for years 5 to 10.",
            metadata={"chunk_id": "pto", "page_number": 38},
        ),
        LoadedDocument(
            content="Form HR-402 is used for bereavement travel.",
            metadata={"chunk_id": "form", "page_number": 39},
        ),
        LoadedDocument(content="Work from home requires supervisor approval."),
    ]


class FakeVectorStore:
    def __init__(self, documents):
        self.documents = documents

    def similarity_search(self, query: str, *, k: int):
        token = "pto" if "pto" in query.lower() else "bereavement"
        matches = [doc for doc in self.documents if token in doc.content.lower()]
        return [(doc, 1.0) for doc in matches[:k]]

    def get_all_documents(self):
        return self.documents


def test_semantic_retriever_returns_relevant_cited_chunk():
    retriever = HRRetriever(RetrieverConfig(top_k=1), vector_store=FakeVectorStore(make_store()))
    results = retriever.retrieve("PTO policy")
    assert results[0].metadata["chunk_id"] == "pto"
    assert "p. 38" in results[0].citation


def test_bm25_finds_exact_form_number():
    results = BM25Retriever(FakeVectorStore(make_store()).get_all_documents()).search(
        ["form", "hr", "402"], k=1
    )
    assert results[0].metadata["chunk_id"] == "form"


def test_rrf_ranks_shared_result_first():
    first = RetrievedChunk(content="A", score=0.9, metadata={"chunk_id": "a"})
    shared = RetrievedChunk(content="B", score=0.8, metadata={"chunk_id": "b"})
    merged = reciprocal_rank_fusion(
        {"semantic": [first, shared], "bm25": [shared]}, rrf_k=60
    )
    assert merged[0].metadata["chunk_id"] == "b"
