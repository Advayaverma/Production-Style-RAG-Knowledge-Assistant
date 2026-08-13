import pytest
import numpy as np
import shutil
from pathlib import Path
from app.retrieval.vector_search import FAISSIndex

def test_faiss_index_basic():
    dimension = 4
    index = FAISSIndex(dimension=dimension)
    
    # Check initial state
    assert index.dimension == 4
    assert index.current_id == 0
    
    # Prepare dummy data
    chunks = [
        {"text": "Apple fruit details", "document": "apple.txt", "page": 1},
        {"text": "Information about Boeing planes", "document": "boeing.txt", "page": 2},
    ]
    
    # 2 embeddings (dimension 4)
    # apple vector: high first dimension
    # boeing vector: high last dimension
    embeddings = np.array([
        [1.0, 0.1, 0.0, 0.0],
        [0.0, 0.0, 0.1, 1.0]
    ], dtype=np.float32)
    
    index.add_chunks(chunks, embeddings)
    
    # Check state after add
    assert index.current_id == 2
    assert len(index.metadata) == 2
    assert index.metadata[0]["text"] == "Apple fruit details"
    
    # Search with a query similar to apple [1.0, 0.0, 0.0, 0.0]
    query = np.array([0.9, 0.0, 0.0, 0.0], dtype=np.float32)
    results = index.search(query, top_k=2)
    
    assert len(results) == 2
    # The first result should be the apple chunk
    assert results[0][0]["text"] == "Apple fruit details"
    # Similarity score should be near 1.0 (since they are almost parallel)
    assert results[0][1] > 0.95

def test_faiss_index_save_load(tmp_path):
    dimension = 3
    index = FAISSIndex(dimension=dimension)
    
    chunks = [
        {"text": "Quantum computing notes", "document": "physics.txt", "page": 5}
    ]
    embeddings = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
    index.add_chunks(chunks, embeddings)
    
    save_dir = tmp_path / "faiss_test_store"
    index.save(save_dir)
    
    # Load into a new index instance
    loaded_index = FAISSIndex.load(save_dir)
    
    assert loaded_index.dimension == 3
    assert loaded_index.current_id == 1
    assert loaded_index.metadata[0]["text"] == "Quantum computing notes"
    
    # Query loaded index
    query = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    results = loaded_index.search(query, top_k=1)
    assert len(results) == 1
    assert results[0][0]["document"] == "physics.txt"
    assert results[0][1] > 0.99
