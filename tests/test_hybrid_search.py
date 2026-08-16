import numpy as np
import pytest
from app.retrieval.vector_search import FAISSIndex
from app.retrieval.bm25_search import BM25Index
from app.retrieval.hybrid_search import HybridRetriever

class MockEmbeddingGenerator:
    """Mock embedding generator for deterministic testing without loading model weights."""
    embedding_dim = 4

    def generate(self, text):
        if isinstance(text, list):
            return np.array([[1.0, 0.0, 0.0, 0.0] for _ in text], dtype=np.float32)
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

def test_hybrid_empty_retriever():
    """Verify hybrid search on empty indices returns empty list."""
    faiss_idx = FAISSIndex(dimension=4)
    bm25_idx = BM25Index()
    retriever = HybridRetriever(faiss_idx, bm25_idx, MockEmbeddingGenerator())
    
    results = retriever.search("sample query", top_k=5, mode="hybrid")
    assert results == []

def test_hybrid_rrf_fusion():
    """Verify Reciprocal Rank Fusion ranks documents present in both lists higher."""
    faiss_idx = FAISSIndex(dimension=4)
    bm25_idx = BM25Index()
    mock_embed = MockEmbeddingGenerator()

    # Create distinct chunks
    c1 = {"document": "docA.txt", "page": 1, "text": "Exact keyword match and high semantic overlap."}
    c2 = {"document": "docB.txt", "page": 1, "text": "Semantic only overlap with query terms."}
    c3 = {"document": "docC.txt", "page": 1, "text": "Keyword only without vector match."}

    # Add to BM25 (c1 and c3 match keyword "Exact")
    bm25_idx.add_chunks([c1, c2, c3])

    # Add to FAISS with custom vectors
    # c1 has vector [1, 0, 0, 0], c2 has [0.9, 0.1, 0, 0], c3 has [0, 0, 0, 1]
    embeddings = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ], dtype=np.float32)
    faiss_idx.add_chunks([c1, c2, c3], embeddings)

    retriever = HybridRetriever(faiss_idx, bm25_idx, mock_embed, default_rrf_k=60)
    
    # Search for "Exact keyword"
    results = retriever.search("Exact keyword", top_k=3, mode="hybrid", fusion_strategy="rrf")
    assert len(results) > 0
    top_doc = results[0][0]
    assert top_doc["document"] == "docA.txt"

def test_hybrid_weighted_fusion():
    """Verify weighted score fusion balances sparse and dense modes according to alpha."""
    faiss_idx = FAISSIndex(dimension=4)
    bm25_idx = BM25Index()
    mock_embed = MockEmbeddingGenerator()

    c1 = {"document": "dense_target.txt", "page": 1, "text": "General overview text without specific keywords."}
    c2 = {"document": "sparse_target.txt", "page": 1, "text": "UniqueKeywordXYZ is specifically mentioned here."}

    bm25_idx.add_chunks([c1, c2])
    
    # Dense vectors: c1 matches query [1,0,0,0], c2 does not [0,1,0,0]
    embeddings = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0]
    ], dtype=np.float32)
    faiss_idx.add_chunks([c1, c2], embeddings)

    retriever = HybridRetriever(faiss_idx, bm25_idx, mock_embed)

    # Search with alpha=1.0 (pure dense priority)
    dense_heavy = retriever.search("UniqueKeywordXYZ", top_k=1, mode="hybrid", fusion_strategy="weighted", alpha=1.0)
    assert dense_heavy[0][0]["document"] == "dense_target.txt"

    # Search with alpha=0.0 (pure sparse priority)
    sparse_heavy = retriever.search("UniqueKeywordXYZ", top_k=1, mode="hybrid", fusion_strategy="weighted", alpha=0.0)
    assert sparse_heavy[0][0]["document"] == "sparse_target.txt"

def test_retrieval_modes():
    """Verify mode selector switches between dense, sparse, and hybrid."""
    faiss_idx = FAISSIndex(dimension=4)
    bm25_idx = BM25Index()
    mock_embed = MockEmbeddingGenerator()

    chunk = {"document": "test.txt", "page": 1, "text": "Sample text for indexing."}
    bm25_idx.add_chunks([chunk])
    faiss_idx.add_chunks([chunk], np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))

    retriever = HybridRetriever(faiss_idx, bm25_idx, mock_embed)

    dense_res = retriever.search("sample", top_k=1, mode="dense")
    assert len(dense_res) == 1

    sparse_res = retriever.search("sample", top_k=1, mode="sparse")
    assert len(sparse_res) == 1

    hybrid_res = retriever.search("sample", top_k=1, mode="hybrid")
    assert len(hybrid_res) == 1
