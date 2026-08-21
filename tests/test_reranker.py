import numpy as np
import pytest
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.vector_search import FAISSIndex
from app.retrieval.bm25_search import BM25Index
from app.retrieval.hybrid_search import HybridRetriever

class MockCrossEncoderModel:
    """Mock CrossEncoder for fast, deterministic unit tests."""
    def __init__(self, model_name=None, device=None):
        self.model_name = model_name

    def predict(self, pairs):
        # Higher score if passage contains 'target' or 'exact'
        scores = []
        for query, text in pairs:
            score = 0.0
            if "exact" in text.lower():
                score += 5.0
            if "target" in text.lower():
                score += 3.0
            if "distractor" in text.lower():
                score -= 2.0
            scores.append(score)
        return scores

class MockEmbeddingGenerator:
    """Mock embedding generator for deterministic testing."""
    embedding_dim = 4

    def generate(self, text):
        if isinstance(text, list):
            return np.array([[1.0, 0.0, 0.0, 0.0] for _ in text], dtype=np.float32)
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

def test_reranker_empty_inputs():
    """Verify reranker returns empty list when query or candidates are empty."""
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = MockCrossEncoderModel()

    assert reranker.rerank("", [{"text": "sample"}]) == []
    assert reranker.rerank("query", []) == []
    assert reranker.rerank("   ", [{"text": "sample"}]) == []

def test_reranker_reordering():
    """Verify cross-encoder scores correctly reorder candidates."""
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = MockCrossEncoderModel()

    c1 = {"document": "doc1.txt", "page": 1, "text": "A distractor passage with low relevance."}
    c2 = {"document": "doc2.txt", "page": 1, "text": "A target passage with moderate relevance."}
    c3 = {"document": "doc3.txt", "page": 1, "text": "An exact match passage with high relevance."}

    # Initial order: [c1, c2, c3]
    candidates = [c1, c2, c3]
    results = reranker.rerank("find exact match", candidates, top_k=3)

    assert len(results) == 3
    # c3 (exact: +5) > c2 (target: +3) > c1 (distractor: -2)
    assert results[0][0]["document"] == "doc3.txt"
    assert results[0][1] == 5.0
    assert results[1][0]["document"] == "doc2.txt"
    assert results[1][1] == 3.0
    assert results[2][0]["document"] == "doc1.txt"
    assert results[2][1] == -2.0

def test_reranker_tuple_candidates_and_top_k():
    """Verify reranker handles list of (chunk_dict, score) tuples and respects top_k."""
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = MockCrossEncoderModel()

    c1 = {"document": "doc1.txt", "page": 1, "text": "A distractor passage."}
    c2 = {"document": "doc2.txt", "page": 1, "text": "The exact passage required."}

    candidates = [(c1, 0.95), (c2, 0.40)]  # Initial first-stage ranking put distractor first
    results = reranker.rerank("query", candidates, top_k=1)

    assert len(results) == 1
    assert results[0][0]["document"] == "doc2.txt"

def test_hybrid_retriever_with_reranker():
    """Verify HybridRetriever integrates with CrossEncoderReranker when rerank=True."""
    faiss_idx = FAISSIndex(dimension=4)
    bm25_idx = BM25Index()
    mock_embed = MockEmbeddingGenerator()

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = MockCrossEncoderModel()

    c1 = {"document": "docA.txt", "page": 1, "text": "Distractor passage with matching keywords."}
    c2 = {"document": "docB.txt", "page": 1, "text": "Exact target passage with true answer."}

    bm25_idx.add_chunks([c1, c2])
    embeddings = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.8, 0.2, 0.0, 0.0]
    ], dtype=np.float32)
    faiss_idx.add_chunks([c1, c2], embeddings)

    retriever = HybridRetriever(
        faiss_index=faiss_idx,
        bm25_index=bm25_idx,
        embedding_generator=mock_embed,
        reranker=reranker
    )

    # With rerank=False, c1 might be ranked higher due to FAISS vector [1.0, 0, 0, 0]
    no_rerank = retriever.search("query", top_k=2, mode="hybrid", rerank=False)
    assert no_rerank[0][0]["document"] == "docA.txt"

    # With rerank=True, reranker boosts c2 (has 'exact' and 'target')
    with_rerank = retriever.search("query", top_k=2, mode="hybrid", rerank=True, rerank_candidates_k=5)
    assert with_rerank[0][0]["document"] == "docB.txt"

def test_hybrid_retriever_rerank_without_reranker_raises():
    """Verify ValueError is raised if rerank=True but no reranker is supplied."""
    faiss_idx = FAISSIndex(dimension=4)
    bm25_idx = BM25Index()
    retriever = HybridRetriever(faiss_idx, bm25_idx, MockEmbeddingGenerator(), reranker=None)

    with pytest.raises(ValueError, match="CrossEncoderReranker is required"):
        retriever.search("query", top_k=2, rerank=True)
