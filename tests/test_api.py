import os
import io
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from app.main import app
from app.services import reset_indices, get_faiss_index, get_bm25_index

client = TestClient(app)

@pytest.fixture(autouse=True)
def clean_index():
    """Fixture to ensure both FAISS and BM25 indices are reset for each test."""
    reset_indices()
    yield

def test_api_root():
    """Verify that root endpoint returns health status."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_upload_invalid_extension():
    """Verify that unsupported extensions are rejected."""
    file_data = {"file": ("test.png", b"fake image bytes", "image/png")}
    response = client.post("/api/documents/upload", files=file_data)
    assert response.status_code == 400
    assert "Unsupported file extension" in response.json()["detail"]

def test_upload_invalid_strategy():
    """Verify that unsupported strategies are rejected."""
    file_data = {"file": ("test.txt", b"simple text content for testing", "text/plain")}
    response = client.post("/api/documents/upload", files=file_data, params={"strategy": "invalid_strat"})
    assert response.status_code == 400
    assert "Unsupported chunking strategy" in response.json()["detail"]

def test_query_empty_index():
    """Verify response behavior when index is empty."""
    query_payload = {"query": "What is overfitting?", "top_k": 3}
    response = client.post("/api/chat/query", json=query_payload)
    assert response.status_code == 200
    data = response.json()
    assert "No documents have been indexed yet" in data["answer"]
    assert data["sources"] == []

def test_upload_and_hybrid_query_flow():
    """Verify end-to-end integration: uploading document, dual indexing, and hybrid RAG query response."""
    # 1. Ingest document
    file_content = (
        "Gradient descent is an optimization algorithm used to minimize some function by iteratively "
        "moving in the direction of steepest descent. In machine learning, it is used to update the "
        "parameters of our model. Training loss decreases as we optimize."
    )
    file_data = {"file": ("optimization.txt", file_content.encode("utf-8"), "text/plain")}
    
    upload_response = client.post(
        "/api/documents/upload", 
        files=file_data, 
        params={"strategy": "word", "chunk_size": 20, "overlap": 5}
    )
    assert upload_response.status_code == 200
    upload_data = upload_response.json()
    assert upload_data["status"] == "success"
    assert upload_data["data"]["filename"] == "optimization.txt"
    assert upload_data["data"]["chunks_generated"] > 0
    assert upload_data["data"]["total_indexed_vectors"] > 0
    assert upload_data["data"]["total_indexed_sparse_docs"] > 0
    
    # Verify index state
    faiss_idx = get_faiss_index()
    bm25_idx = get_bm25_index()
    assert faiss_idx.index.ntotal > 0
    assert bm25_idx.corpus_size > 0

    # 2. Query with high threshold (should filter out chunks)
    query_payload = {
        "query": "How does cooking pasta work?", 
        "top_k": 2, 
        "mode": "dense",
        "similarity_threshold": 0.95
    }
    response = client.post("/api/chat/query", json=query_payload)
    assert response.status_code == 200
    data = response.json()
    assert "I couldn't find enough relevant information" in data["answer"]
    assert data["sources"] == []

    # 3. Query with Hybrid Mode (default RRF)
    with patch("app.api.chat.llm.generate") as mock_generate:
        mock_generate.return_value = "Gradient descent is an optimization algorithm used to minimize training loss."
        
        query_payload = {
            "query": "What is gradient descent?", 
            "top_k": 2, 
            "mode": "hybrid",
            "fusion_strategy": "rrf"
        }
        response = client.post("/api/chat/query", json=query_payload)
        
        assert response.status_code == 200
        data = response.json()
        
        assert "optimization algorithm" in data["answer"]
        assert len(data["sources"]) > 0
        assert data["sources"][0]["document"] == "optimization.txt"
        assert "Gradient descent" in data["sources"][0]["text"]
        mock_generate.assert_called_once()

    # 4. Query with Sparse (BM25) Mode
    with patch("app.api.chat.llm.generate") as mock_generate:
        mock_generate.return_value = "BM25 keyword search response."
        query_payload = {
            "query": "steepest descent optimization", 
            "top_k": 1, 
            "mode": "sparse"
        }
        response = client.post("/api/chat/query", json=query_payload)
        assert response.status_code == 200
        data = response.json()
        assert len(data["sources"]) > 0
        assert "optimization.txt" in data["sources"][0]["document"]

    # 5. Query with Weighted Hybrid Mode
    with patch("app.api.chat.llm.generate") as mock_generate:
        mock_generate.return_value = "Weighted hybrid response."
        query_payload = {
            "query": "machine learning parameters", 
            "top_k": 2, 
            "mode": "hybrid",
            "fusion_strategy": "weighted",
            "alpha": 0.6
        }
        response = client.post("/api/chat/query", json=query_payload)
        assert response.status_code == 200
        data = response.json()
        assert len(data["sources"]) > 0

    # 6. Query with Cross-Encoder Reranking
    with patch("app.api.chat.llm.generate") as mock_generate, \
         patch("app.retrieval.reranker.CrossEncoderReranker.rerank") as mock_rerank:
        mock_generate.return_value = "Reranked answer."
        mock_rerank.return_value = [
            ({"document": "optimization.txt", "page": 1, "text": "Gradient descent is an optimization algorithm"}, 0.99)
        ]
        query_payload = {
            "query": "What is gradient descent?",
            "top_k": 1,
            "mode": "hybrid",
            "rerank": True,
            "rerank_candidates_k": 10,
            "use_cache": False
        }
        response = client.post("/api/chat/query", json=query_payload)
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "Reranked answer."
        assert len(data["sources"]) == 1
        assert data["sources"][0]["document"] == "optimization.txt"
        mock_rerank.assert_called_once()

def test_document_summary_reset_and_delete():
    """Verify document summary retrieval, selective deletion, and full index reset."""
    # 1. Initially summary is empty
    summary_resp = client.get("/api/documents/summary")
    assert summary_resp.status_code == 200
    summary_data = summary_resp.json()
    assert summary_data["total_documents"] == 0
    assert summary_data["total_vectors"] == 0
    
    # 2. Upload doc1 and doc2
    doc1 = {"file": ("doc1.txt", b"First document text about neural networks.", "text/plain")}
    doc2 = {"file": ("doc2.txt", b"Second document text about support vector machines.", "text/plain")}
    
    client.post("/api/documents/upload", files=doc1)
    client.post("/api/documents/upload", files=doc2)
    
    summary_resp = client.get("/api/documents/summary")
    assert summary_resp.status_code == 200
    summary_data = summary_resp.json()
    assert summary_data["total_documents"] == 2
    assert summary_data["total_vectors"] >= 2
    assert summary_data["total_sparse_docs"] >= 2
    
    # 3. Delete doc1
    del_resp = client.delete("/api/documents/doc1.txt")
    assert del_resp.status_code == 200
    del_data = del_resp.json()
    assert del_data["status"] == "success"
    assert del_data["faiss_chunks_removed"] > 0
    
    summary_resp = client.get("/api/documents/summary")
    summary_data = summary_resp.json()
    assert summary_data["total_documents"] == 1
    assert summary_data["documents"][0]["filename"] == "doc2.txt"
    
    # 4. Reset all indices
    reset_resp = client.post("/api/documents/reset")
    assert reset_resp.status_code == 200
    
    summary_resp = client.get("/api/documents/summary")
    summary_data = summary_resp.json()
    assert summary_data["total_documents"] == 0
    assert summary_data["total_vectors"] == 0

