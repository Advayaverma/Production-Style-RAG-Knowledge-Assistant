import time
import re
import string
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set, Union
from dataclasses import dataclass, field, asdict
import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

from app.ingestion.embeddings import EmbeddingGenerator

def normalize_query_text(query: str) -> str:
    """Normalizes query text for exact matching: lowercase, strip punctuation, and collapse whitespace."""
    if not query:
        return ""
    # Lowercase
    text = query.lower().strip()
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Collapse multiple whitespaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


@dataclass
class CacheEntry:
    """Represents a cached query and its generated RAG response."""
    query: str
    normalized_query: str
    answer: str
    sources: List[Dict[str, Any]]
    documents_referenced: List[str] = field(default_factory=list)
    embedding: Optional[List[float]] = None
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    hit_count: int = 0

    def is_expired(self, ttl_seconds: Optional[float]) -> bool:
        """Checks if the cache entry has exceeded its Time-To-Live (TTL)."""
        if ttl_seconds is None or ttl_seconds <= 0:
            return False
        return (time.time() - self.created_at) > ttl_seconds

    def to_dict(self) -> Dict[str, Any]:
        """Converts cache entry to a serializable dictionary."""
        return {
            "query": self.query,
            "normalized_query": self.normalized_query,
            "answer": self.answer,
            "sources": self.sources,
            "documents_referenced": self.documents_referenced,
            "embedding": self.embedding,
            "created_at": self.created_at,
            "last_accessed_at": self.last_accessed_at,
            "hit_count": self.hit_count
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CacheEntry":
        """Instantiates a CacheEntry from dictionary data."""
        return cls(
            query=data["query"],
            normalized_query=data.get("normalized_query", normalize_query_text(data["query"])),
            answer=data["answer"],
            sources=data.get("sources", []),
            documents_referenced=data.get("documents_referenced", []),
            embedding=data.get("embedding"),
            created_at=data.get("created_at", time.time()),
            last_accessed_at=data.get("last_accessed_at", time.time()),
            hit_count=data.get("hit_count", 0)
        )


@dataclass
class CacheStats:
    """Telemetry and performance metrics for the Semantic Cache."""
    total_requests: int = 0
    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0
    evictions: int = 0
    estimated_latency_saved_ms: float = 0.0

    @property
    def total_hits(self) -> int:
        return self.exact_hits + self.semantic_hits

    @property
    def hit_rate(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return round(float(self.total_hits / self.total_requests), 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "total_hits": self.total_hits,
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "hit_rate_pct": round(self.hit_rate * 100, 2),
            "evictions": self.evictions,
            "estimated_latency_saved_ms": round(self.estimated_latency_saved_ms, 2)
        }


class SemanticCache:
    """Two-tier Semantic Cache combining exact string normalization and FAISS vector similarity search.
    
    Features:
    - Tier 1: O(1) Exact Match lookup for identical / normalized queries.
    - Tier 2: FAISS Cosine Vector Similarity lookup for semantic paraphrases (similarity >= threshold).
    - LRU (Least Recently Used) Eviction when capacity is exceeded.
    - TTL (Time To Live) expiration support.
    - Document-aware invalidation when ingested documents change.
    - Real-time telemetry (hit rate, exact vs semantic hits, estimated latency savings).
    """

    def __init__(
        self,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        default_similarity_threshold: float = 0.90,
        max_entries: int = 1000,
        ttl_seconds: Optional[float] = 86400.0,  # 24 hours default
        dimension: int = 384,
        avg_llm_latency_ms: float = 1200.0
    ):
        """Initializes the SemanticCache.
        
        Args:
            embedding_generator: EmbeddingGenerator for computing query embeddings.
            default_similarity_threshold: Cosine similarity threshold for semantic cache hits (0.0 to 1.0).
            max_entries: Maximum number of entries before LRU eviction.
            ttl_seconds: Time-To-Live in seconds for cache entries. None for no expiration.
            dimension: Dimension of query embedding vectors (default 384 for MiniLM).
            avg_llm_latency_ms: Estimated average RAG generation latency saved on cache hit.
        """
        self.embedding_generator = embedding_generator
        self.default_similarity_threshold = default_similarity_threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.dimension = dimension
        self.avg_llm_latency_ms = avg_llm_latency_ms
        
        # In-memory indices
        self.exact_map: Dict[str, CacheEntry] = {}
        self.entries: List[CacheEntry] = []
        self.stats = CacheStats()
        
        # FAISS vector index for semantic queries
        self._init_vector_index()

    def _init_vector_index(self):
        """Initializes the FAISS inner-product index for normalized cosine similarity search."""
        if faiss is not None:
            self.vector_index = faiss.IndexFlatIP(self.dimension)
        else:
            self.vector_index = None

    def __len__(self) -> int:
        return len(self.entries)

    def _rebuild_vector_index(self):
        """Rebuilds the FAISS vector index from all active entries."""
        self._init_vector_index()
        if self.vector_index is not None and self.entries:
            valid_embeddings = []
            for entry in self.entries:
                if entry.embedding is not None and len(entry.embedding) == self.dimension:
                    vec = np.array(entry.embedding, dtype=np.float32)
                    norm = np.linalg.norm(vec)
                    if norm > 0:
                        vec = vec / norm
                    valid_embeddings.append(vec)
                else:
                    # Fallback zero vector
                    valid_embeddings.append(np.zeros(self.dimension, dtype=np.float32))
            
            if valid_embeddings:
                matrix = np.vstack(valid_embeddings).astype(np.float32)
                self.vector_index.add(matrix)

    def _evict_lru(self):
        """Evicts the least recently accessed entry when capacity is exceeded."""
        if not self.entries:
            return
            
        # Find entry with minimum last_accessed_at
        min_idx = 0
        min_time = self.entries[0].last_accessed_at
        for idx, entry in enumerate(self.entries):
            if entry.last_accessed_at < min_time:
                min_time = entry.last_accessed_at
                min_idx = idx
                
        evicted = self.entries.pop(min_idx)
        if evicted.normalized_query in self.exact_map:
            del self.exact_map[evicted.normalized_query]
            
        self.stats.evictions += 1
        self._rebuild_vector_index()

    def get(
        self,
        query: str,
        similarity_threshold: Optional[float] = None,
        query_embedding: Optional[np.ndarray] = None
    ) -> Optional[Tuple[CacheEntry, str, float]]:
        """Queries the cache for an exact or semantically similar match.
        
        Args:
            query: The user query string.
            similarity_threshold: Optional override for the semantic similarity threshold.
            query_embedding: Optional precomputed query embedding.
            
        Returns:
            Tuple of (CacheEntry, cache_type, similarity_score) if hit, or None if miss.
            cache_type is 'exact' or 'semantic'.
        """
        if not query or not query.strip():
            return None
            
        self.stats.total_requests += 1
        threshold = similarity_threshold if similarity_threshold is not None else self.default_similarity_threshold
        norm_q = normalize_query_text(query)
        current_time = time.time()
        
        # 1. Tier 1: Exact Hash Match
        if norm_q in self.exact_map:
            entry = self.exact_map[norm_q]
            if entry.is_expired(self.ttl_seconds):
                # Evict expired entry
                self._evict_entry(entry)
            else:
                entry.last_accessed_at = current_time
                entry.hit_count += 1
                self.stats.exact_hits += 1
                self.stats.estimated_latency_saved_ms += self.avg_llm_latency_ms
                return entry, "exact", 1.0

        # 2. Tier 2: Semantic Vector Similarity Search
        if len(self.entries) > 0 and self.vector_index is not None and self.vector_index.ntotal > 0:
            # Generate query embedding if not provided
            if query_embedding is None and self.embedding_generator is not None:
                query_embedding = self.embedding_generator.generate(query)
                
            if query_embedding is not None:
                vec = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                    
                distances, indices = self.vector_index.search(vec, 1)
                if len(indices) > 0 and indices[0][0] >= 0:
                    best_idx = int(indices[0][0])
                    best_score = float(distances[0][0])
                    
                    if best_idx < len(self.entries) and best_score >= threshold:
                        candidate_entry = self.entries[best_idx]
                        if candidate_entry.is_expired(self.ttl_seconds):
                            self._evict_entry(candidate_entry)
                        else:
                            candidate_entry.last_accessed_at = current_time
                            candidate_entry.hit_count += 1
                            self.stats.semantic_hits += 1
                            self.stats.estimated_latency_saved_ms += self.avg_llm_latency_ms
                            return candidate_entry, "semantic", round(best_score, 4)

        # 3. Cache Miss
        self.stats.misses += 1
        return None

    def put(
        self,
        query: str,
        answer: str,
        sources: List[Dict[str, Any]],
        query_embedding: Optional[Union[np.ndarray, List[float]]] = None,
        documents_referenced: Optional[List[str]] = None
    ) -> CacheEntry:
        """Stores a new query, answer, citations, and embedding into the cache.
        
        Args:
            query: The user query string.
            answer: Generated LLM response.
            sources: List of source citations used in the answer.
            query_embedding: Optional query vector.
            documents_referenced: Optional list of document names cited.
            
        Returns:
            The created CacheEntry.
        """
        if not query or not query.strip():
            raise ValueError("Query string cannot be empty.")
            
        norm_q = normalize_query_text(query)
        
        # Extract referenced document filenames if not explicitly passed
        if documents_referenced is None:
            doc_set: Set[str] = set()
            for s in sources:
                doc_name = s.get("document") if isinstance(s, dict) else getattr(s, "document", None)
                if doc_name:
                    doc_set.add(str(doc_name))
            documents_referenced = list(doc_set)
            
        # Compute embedding if missing
        if query_embedding is None and self.embedding_generator is not None:
            query_embedding = self.embedding_generator.generate(query)
            
        embedding_list = None
        if query_embedding is not None:
            if isinstance(query_embedding, np.ndarray):
                embedding_list = query_embedding.flatten().tolist()
            else:
                embedding_list = list(query_embedding)
                
        # If entry with exact normalized query already exists, update it
        if norm_q in self.exact_map:
            existing = self.exact_map[norm_q]
            existing.answer = answer
            existing.sources = sources
            existing.documents_referenced = documents_referenced
            existing.embedding = embedding_list
            existing.last_accessed_at = time.time()
            self._rebuild_vector_index()
            return existing
            
        # Check capacity and evict if full
        if len(self.entries) >= self.max_entries:
            self._evict_lru()
            
        entry = CacheEntry(
            query=query,
            normalized_query=norm_q,
            answer=answer,
            sources=sources,
            documents_referenced=documents_referenced,
            embedding=embedding_list,
            created_at=time.time(),
            last_accessed_at=time.time(),
            hit_count=0
        )
        
        self.exact_map[norm_q] = entry
        self.entries.append(entry)
        
        # Add embedding to FAISS vector index
        if self.vector_index is not None and embedding_list is not None:
            vec = np.array(embedding_list, dtype=np.float32).reshape(1, -1)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            self.vector_index.add(vec)
            
        return entry

    def _evict_entry(self, entry: CacheEntry):
        """Removes a single entry from both exact_map and entries list."""
        if entry.normalized_query in self.exact_map:
            del self.exact_map[entry.normalized_query]
        if entry in self.entries:
            self.entries.remove(entry)
        self.stats.evictions += 1
        self._rebuild_vector_index()

    def invalidate_document(self, document_name: str) -> int:
        """Invalidates all cache entries that reference a specific document.
        
        Args:
            document_name: Filename of the modified or deleted document.
            
        Returns:
            Number of invalidated entries.
        """
        if not document_name:
            return 0
            
        doc_lower = document_name.lower().strip()
        to_evict = []
        
        for entry in self.entries:
            for d in entry.documents_referenced:
                if d.lower().strip() == doc_lower:
                    to_evict.append(entry)
                    break
                    
        for entry in to_evict:
            if entry.normalized_query in self.exact_map:
                del self.exact_map[entry.normalized_query]
            if entry in self.entries:
                self.entries.remove(entry)
            self.stats.evictions += 1
            
        if to_evict:
            self._rebuild_vector_index()
            
        return len(to_evict)

    def clear(self, reset_stats: bool = False):
        """Clears all cached entries and rebuilds the vector index."""
        self.exact_map.clear()
        self.entries.clear()
        self._init_vector_index()
        if reset_stats:
            self.stats = CacheStats()

    def get_stats(self) -> Dict[str, Any]:
        """Returns the current cache statistics and metrics dictionary."""
        stats_dict = self.stats.to_dict()
        stats_dict["total_entries"] = len(self.entries)
        stats_dict["max_entries"] = self.max_entries
        stats_dict["ttl_seconds"] = self.ttl_seconds
        stats_dict["default_similarity_threshold"] = self.default_similarity_threshold
        return stats_dict

    def save(self, directory: Union[str, Path]):
        """Persists the cache entries and metadata to disk."""
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)
        
        metadata = {
            "version": "1.0.0",
            "default_similarity_threshold": self.default_similarity_threshold,
            "max_entries": self.max_entries,
            "ttl_seconds": self.ttl_seconds,
            "dimension": self.dimension,
            "stats": self.stats.to_dict(),
            "entries": [e.to_dict() for e in self.entries]
        }
        
        with open(dir_path / "cache_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
            
        if self.vector_index is not None and faiss is not None:
            faiss.write_index(self.vector_index, str(dir_path / "cache_index.faiss"))

    @classmethod
    def load(
        cls,
        directory: Union[str, Path],
        embedding_generator: Optional[EmbeddingGenerator] = None
    ) -> "SemanticCache":
        """Loads a persisted SemanticCache instance from disk."""
        dir_path = Path(directory)
        metadata_file = dir_path / "cache_metadata.json"
        
        if not metadata_file.exists():
            raise FileNotFoundError(f"Cache metadata not found at {metadata_file}")
            
        with open(metadata_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
            
        cache = cls(
            embedding_generator=embedding_generator,
            default_similarity_threshold=meta.get("default_similarity_threshold", 0.90),
            max_entries=meta.get("max_entries", 1000),
            ttl_seconds=meta.get("ttl_seconds", 86400.0),
            dimension=meta.get("dimension", 384)
        )
        
        # Load entries
        raw_entries = meta.get("entries", [])
        for item in raw_entries:
            entry = CacheEntry.from_dict(item)
            cache.entries.append(entry)
            cache.exact_map[entry.normalized_query] = entry
            
        # Load stats
        s_data = meta.get("stats", {})
        cache.stats = CacheStats(
            total_requests=s_data.get("total_requests", 0),
            exact_hits=s_data.get("exact_hits", 0),
            semantic_hits=s_data.get("semantic_hits", 0),
            misses=s_data.get("misses", 0),
            evictions=s_data.get("evictions", 0),
            estimated_latency_saved_ms=s_data.get("estimated_latency_saved_ms", 0.0)
        )
        
        # Load FAISS index or rebuild
        index_file = dir_path / "cache_index.faiss"
        if index_file.exists() and faiss is not None:
            cache.vector_index = faiss.read_index(str(index_file))
        else:
            cache._rebuild_vector_index()
            
        return cache
