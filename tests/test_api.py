import os
import io
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from app.main import app
from app.services import reset_faiss_index, get_faiss_index

client = TestClient(app)

@pytest.fixture(autouse=True)
def clean_index():
    """Fixture to ensure the index is reset for each test."""
    reset_faiss_index()
    yield

def test_api_root():
    """Verify that root endpoint returns health status."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_upload_invalid_extension():
    """Verify that unsupported extensions are rejected."""
    # Send a dummy .png file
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
    query_payload = {"query": "What is overfitting?", "top_k": 3, "similarity_threshold": 0.2}
    response = client.post("/api/chat/query", json=query_payload)
    assert response.status_code == 200
    data = response.json()
    assert "No documents have been indexed yet" in data["answer"]
    assert data["sources"] == []

def test_upload_and_query_flow():
    """Verify end-to-end integration: uploading document, vector search, and RAG query response."""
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
    
    # Verify vector count in global index is updated
    index = get_faiss_index()
    assert index.index.ntotal > 0

    # 2. Query with high threshold (should filter out chunks)
    query_payload = {
        "query": "How does cooking pasta work?", 
        "top_k": 2, 
        "similarity_threshold": 0.95
    }
    response = client.post("/api/chat/query", json=query_payload)
    assert response.status_code == 200
    data = response.json()
    assert "I couldn't find enough relevant information" in data["answer"]
    assert data["sources"] == []

    # 3. Query with normal threshold
    # Mock LLM API generation call to avoid network calls and API key checks
    with patch("app.api.chat.llm.generate") as mock_generate:
        mock_generate.return_value = "Gradient descent is an optimization algorithm used to minimize training loss."
        
        query_payload = {
            "query": "What is gradient descent?", 
            "top_k": 2, 
            "similarity_threshold": 0.1
        }
        response = client.post("/api/chat/query", json=query_payload)
        
        assert response.status_code == 200
        data = response.json()
        
        # Verify mocked LLM answer
        assert "optimization algorithm" in data["answer"]
        # Verify structured sources exist
        assert len(data["sources"]) > 0
        assert data["sources"][0]["document"] == "optimization.txt"
        assert "Gradient descent" in data["sources"][0]["text"]
        
        # Verify mock was called
        mock_generate.assert_called_once()
