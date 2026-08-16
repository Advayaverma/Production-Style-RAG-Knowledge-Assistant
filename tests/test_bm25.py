import os
import shutil
import tempfile
import pytest
from app.retrieval.bm25_search import BM25Index

def test_bm25_tokenization():
    """Verify tokenizer lowercases, removes punctuation, and handles alphanumeric terms."""
    text = "Project PA-2026: Antigravity-Core v1.0 is FAST!"
    tokens = BM25Index.tokenize(text)
    assert "project" in tokens
    assert "pa-2026" in tokens or "pa" in tokens
    assert "antigravity-core" in tokens or "antigravity" in tokens
    assert "fast" in tokens

def test_bm25_empty_index():
    """Verify searching on an empty index returns empty list."""
    index = BM25Index()
    results = index.search("anything")
    assert results == []
    assert index.corpus_size == 0

def test_bm25_search_scoring():
    """Verify BM25 scores exact keyword matches higher and handles rare terms."""
    index = BM25Index()
    chunks = [
        {"document": "doc1.txt", "page": 1, "text": "Python is a dynamic programming language used in machine learning."},
        {"document": "doc2.txt", "page": 1, "text": "FastAPI is a modern, fast web framework for building APIs with Python."},
        {"document": "doc3.txt", "page": 1, "text": "FAISS is a library for efficient similarity search and clustering of dense vectors."}
    ]
    index.add_chunks(chunks)
    assert index.corpus_size == 3
    assert index.avgdl > 0

    # Search for a term only in doc2
    results = index.search("FastAPI framework", top_k=2)
    assert len(results) > 0
    top_chunk, score = results[0]
    assert top_chunk["document"] == "doc2.txt"
    assert score > 0

    # Search for Python (in doc1 and doc2)
    python_results = index.search("Python", top_k=3)
    assert len(python_results) >= 2
    matched_docs = [chunk["document"] for chunk, _ in python_results]
    assert "doc1.txt" in matched_docs
    assert "doc2.txt" in matched_docs
    assert "doc3.txt" not in matched_docs

def test_bm25_save_and_load():
    """Verify saving and loading BM25 index preserves vocabulary and retrieval scores."""
    temp_dir = tempfile.mkdtemp()
    try:
        index = BM25Index()
        chunks = [
            {"document": "guide.md", "page": 1, "text": "Kubernetes orchestrates containerized workloads and services."},
            {"document": "guide.md", "page": 2, "text": "Docker builds lightweight container images."}
        ]
        index.add_chunks(chunks)
        index.save(temp_dir)

        # Ensure index file is created
        assert os.path.exists(os.path.join(temp_dir, "bm25_index.json"))

        # Load into a new index
        loaded_index = BM25Index.load(temp_dir)
        assert loaded_index.corpus_size == 2
        assert loaded_index.current_id == 2
        assert len(loaded_index.metadata) == 2

        results = loaded_index.search("Kubernetes containerized", top_k=1)
        assert len(results) == 1
        assert results[0][0]["document"] == "guide.md"
        assert results[0][0]["page"] == 1
    finally:
        shutil.rmtree(temp_dir)
