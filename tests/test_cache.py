import time
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.cache.semantic_cache import (
    SemanticCache,
    CacheEntry,
    CacheStats,
    normalize_query_text
)

client = TestClient(app)

class MockEmbeddingGenerator:
    embedding_dim = 4
    def __init__(self):
        # Map specific phrases to fixed vectors
        pass

    def generate(self, text):
        if isinstance(text, list):
            return np.array([self._embed_single(t) for t in text], dtype=np.float32)
        return np.array(self._embed_single(text), dtype=np.float32)

    def _embed_single(self, text: str):
        t = text.lower()
        if "photosynthesis" in t or "solar energy" in t or "chlorophyll" in t:
            return [1.0, 0.0, 0.0, 0.0]
        elif "gateway" in t or "timeout" in t or "network" in t:
            return [0.0, 1.0, 0.0, 0.0]
        elif "faiss" in t or "vector" in t:
            return [0.0, 0.0, 1.0, 0.0]
        else:
            return [0.5, 0.5, 0.5, 0.5]


# ============================================================================
# 1. Normalization & CacheEntry Unit Tests
# ============================================================================

def test_normalize_query_text():
    assert normalize_query_text("  What is Photosynthesis?!!  ") == "what is photosynthesis"
    assert normalize_query_text("How   to   fix ERR-8092?") == "how to fix err8092"
    assert normalize_query_text("") == ""
    assert normalize_query_text("   ") == ""


def test_cache_entry_ttl():
    entry = CacheEntry(
        query="test query",
        normalized_query="test query",
        answer="test answer",
        sources=[],
        created_at=time.time() - 100.0  # 100 seconds ago
    )
    # TTL of 50s -> expired
    assert entry.is_expired(ttl_seconds=50.0) is True
    # TTL of 200s -> not expired
    assert entry.is_expired(ttl_seconds=200.0) is False
    # No TTL (None or 0) -> not expired
    assert entry.is_expired(ttl_seconds=None) is False
    assert entry.is_expired(ttl_seconds=0.0) is False


def test_cache_entry_serialization():
    entry = CacheEntry(
        query="Explain RRF",
        normalized_query="explain rrf",
        answer="RRF fuses rankings.",
        sources=[{"document": "doc1.txt", "page": 1, "text": "RRF text"}],
        documents_referenced=["doc1.txt"],
        embedding=[0.1, 0.2, 0.3, 0.4]
    )
    data = entry.to_dict()
    restored = CacheEntry.from_dict(data)
    assert restored.query == entry.query
    assert restored.normalized_query == entry.normalized_query
    assert restored.answer == entry.answer
    assert restored.documents_referenced == ["doc1.txt"]


# ============================================================================
# 2. SemanticCache Core Mechanics
# ============================================================================

def test_semantic_cache_exact_hit():
    mock_embed = MockEmbeddingGenerator()
    cache = SemanticCache(
        embedding_generator=mock_embed,
        default_similarity_threshold=0.90,
        dimension=4
    )

    # Add entry
    cache.put(
        query="What is photosynthesis?",
        answer="Photosynthesis turns sunlight into chemical energy.",
        sources=[{"document": "biology.txt", "page": 1, "text": "sample"}],
        documents_referenced=["biology.txt"]
    )

    # 1. Exact string match
    hit1 = cache.get("What is photosynthesis?")
    assert hit1 is not None
    entry, cache_type, score = hit1
    assert cache_type == "exact"
    assert score == 1.0
    assert entry.answer == "Photosynthesis turns sunlight into chemical energy."
    assert cache.stats.exact_hits == 1

    # 2. Normalized variation match (casing, punctuation, spacing)
    hit2 = cache.get("  WHAT is photosynthesis??!!  ")
    assert hit2 is not None
    _, cache_type2, _ = hit2
    assert cache_type2 == "exact"
    assert cache.stats.exact_hits == 2


def test_semantic_cache_vector_similarity_hit():
    mock_embed = MockEmbeddingGenerator()
    cache = SemanticCache(
        embedding_generator=mock_embed,
        default_similarity_threshold=0.90,
        dimension=4
    )

    # Seed cache with query that maps to [1.0, 0.0, 0.0, 0.0]
    cache.put(
        query="How does solar energy convert to glucose?",
        answer="Chloroplasts absorb solar energy.",
        sources=[{"document": "bio.txt", "page": 1, "text": "bio text"}]
    )

    # Query with semantically equivalent query (maps to [1.0, 0.0, 0.0, 0.0])
    semantic_hit = cache.get("Explain chlorophyll solar energy absorption")
    assert semantic_hit is not None
    entry, cache_type, score = semantic_hit
    assert cache_type == "semantic"
    assert score >= 0.90
    assert cache.stats.semantic_hits == 1

    # Query with dissimilar query (maps to [0.0, 1.0, 0.0, 0.0]) -> miss
    miss = cache.get("Network gateway timeout error")
    assert miss is None
    assert cache.stats.misses == 1


def test_semantic_cache_lru_eviction():
    mock_embed = MockEmbeddingGenerator()
    cache = SemanticCache(
        embedding_generator=mock_embed,
        max_entries=2,
        dimension=4
    )

    cache.put(query="query 1", answer="ans 1", sources=[])
    time.sleep(0.01)
    cache.put(query="query 2", answer="ans 2", sources=[])
    time.sleep(0.01)

    # Access query 1 so query 2 becomes LRU
    cache.get("query 1")

    # Insert 3rd entry -> should evict query 2
    cache.put(query="query 3", answer="ans 3", sources=[])

    assert len(cache) == 2
    assert cache.stats.evictions == 1
    assert "query 1" in cache.exact_map
    assert "query 3" in cache.exact_map
    assert "query 2" not in cache.exact_map


def test_semantic_cache_document_invalidation():
    mock_embed = MockEmbeddingGenerator()
    cache = SemanticCache(
        embedding_generator=mock_embed,
        dimension=4
    )

    cache.put(
        query="What is photosynthesis?",
        answer="Photosynthesis turns sunlight into chemical energy.",
        sources=[{"document": "biology.txt", "page": 1, "text": "..."}],
        documents_referenced=["biology.txt"]
    )
    cache.put(
        query="What causes network gateway timeout?",
        answer="Upstream ACK packet timeout.",
        sources=[{"document": "network.txt", "page": 1, "text": "..."}],
        documents_referenced=["network.txt"]
    )

    assert len(cache) == 2

    # Invalidate biology.txt
    invalidated_count = cache.invalidate_document("biology.txt")
    assert invalidated_count == 1
    assert len(cache) == 1

    # Querying photosynthesis should now miss
    assert cache.get("What is photosynthesis?") is None
    # Network query remains active
    assert cache.get("What causes network gateway timeout?") is not None


def test_semantic_cache_save_and_load(tmp_path):
    mock_embed = MockEmbeddingGenerator()
    cache = SemanticCache(
        embedding_generator=mock_embed,
        default_similarity_threshold=0.85,
        dimension=4
    )

    cache.put(
        query="Photosynthesis overview",
        answer="Light reaction and Calvin cycle.",
        sources=[{"document": "bio.txt", "page": 1, "text": "bio snippet"}]
    )

    save_dir = tmp_path / "cache_storage"
    cache.save(save_dir)

    assert (save_dir / "cache_metadata.json").exists()

    loaded = SemanticCache.load(save_dir, embedding_generator=mock_embed)
    assert len(loaded) == 1
    assert loaded.default_similarity_threshold == 0.85

    hit = loaded.get("Photosynthesis overview")
    assert hit is not None
    assert hit[0].answer == "Light reaction and Calvin cycle."


# ============================================================================
# 3. REST API Endpoint Tests
# ============================================================================

def test_api_cache_stats():
    response = client.get("/api/cache/stats")
    assert response.status_code == 200
    data = response.json()
    assert "total_requests" in data
    assert "hit_rate_pct" in data


def test_api_cache_clear():
    response = client.post("/api/cache/clear?reset_stats=true")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["reset_stats"] is True


def test_api_cache_invalidate():
    response = client.post("/api/cache/invalidate", json={"document_name": "test_doc.txt"})
    assert response.status_code == 200
    data = response.json()
    assert data["document_name"] == "test_doc.txt"
    assert "invalidated_count" in data


def test_api_chat_query_cache_flow(monkeypatch):
    """Test full cycle: cold query miss -> exact cache hit on repeat."""
    # Ensure cache is clear
    client.post("/api/cache/clear?reset_stats=true")

    # Mock LLM and services
    from app.services import get_faiss_index, get_bm25_index, get_embedding_generator
    faiss_idx = get_faiss_index()
    bm25_idx = get_bm25_index()
    embed_gen = get_embedding_generator()

    chunk = {"document": "sample_guide.txt", "page": 1, "text": "FastAPI is a modern web framework."}
    bm25_idx.add_chunks([chunk])
    vectors = embed_gen.generate([chunk["text"]])
    faiss_idx.add_chunks([chunk], vectors)

    # Mock LLM generation to return deterministic answer
    from app.api.chat import llm
    monkeypatch.setattr(llm, "generate", lambda prompt, system_instruction: "FastAPI is a Python web framework.")

    # 1. Cold query (cache miss)
    resp1 = client.post("/api/chat/query", json={
        "query": "What is FastAPI?",
        "use_cache": True
    })
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["cached"] is False
    assert "FastAPI" in data1["answer"]

    # 2. Repeat query (exact cache hit)
    resp2 = client.post("/api/chat/query", json={
        "query": "What is FastAPI?",
        "use_cache": True
    })
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["cached"] is True
    assert data2["cache_type"] == "exact"
    assert data2["answer"] == data1["answer"]

    # Check stats endpoint reflects hit
    stats_resp = client.get("/api/cache/stats")
    stats_data = stats_resp.json()
    assert stats_data["exact_hits"] >= 1
