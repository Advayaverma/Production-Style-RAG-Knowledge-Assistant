import os
from pathlib import Path
from app.ingestion.embeddings import EmbeddingGenerator
from app.retrieval.vector_search import FAISSIndex
from app.retrieval.bm25_search import BM25Index
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.cache.semantic_cache import SemanticCache

# Directories for index storage
DATA_DIR = Path("data")
FAISS_DIR = DATA_DIR / "faiss_index"
BM25_DIR = DATA_DIR / "bm25_index"
CACHE_DIR = DATA_DIR / "semantic_cache"

# Singletons initialized on demand
_embed_gen = None
_faiss_index = None
_bm25_index = None
_reranker = None
_semantic_cache = None

def get_embedding_generator() -> EmbeddingGenerator:
    """Gets or initializes the global singleton for EmbeddingGenerator."""
    global _embed_gen
    if _embed_gen is None:
        _embed_gen = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    return _embed_gen

def get_faiss_index() -> FAISSIndex:
    """Gets or initializes the global singleton for FAISSIndex.
    If a saved index exists on disk, it loads it; otherwise it initializes a new one.
    """
    global _faiss_index
    if _faiss_index is None:
        if FAISS_DIR.exists() and (FAISS_DIR / "index.faiss").exists() and (FAISS_DIR / "metadata.json").exists():
            _faiss_index = FAISSIndex.load(FAISS_DIR)
        else:
            embed_gen = get_embedding_generator()
            _faiss_index = FAISSIndex(dimension=embed_gen.embedding_dim)
    return _faiss_index

def get_bm25_index() -> BM25Index:
    """Gets or initializes the global singleton for BM25Index.
    If a saved index exists on disk, it loads it; otherwise it initializes a new one.
    """
    global _bm25_index
    if _bm25_index is None:
        if BM25_DIR.exists() and (BM25_DIR / "bm25_index.json").exists():
            _bm25_index = BM25Index.load(BM25_DIR)
        else:
            _bm25_index = BM25Index()
    return _bm25_index

def get_reranker() -> CrossEncoderReranker:
    """Gets or initializes the global singleton for CrossEncoderReranker."""
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker

def get_semantic_cache() -> SemanticCache:
    """Gets or initializes the global singleton for SemanticCache."""
    global _semantic_cache
    if _semantic_cache is None:
        embed_gen = get_embedding_generator()
        if CACHE_DIR.exists() and (CACHE_DIR / "cache_metadata.json").exists():
            try:
                _semantic_cache = SemanticCache.load(CACHE_DIR, embedding_generator=embed_gen)
            except Exception:
                _semantic_cache = SemanticCache(
                    embedding_generator=embed_gen,
                    default_similarity_threshold=0.90,
                    max_entries=1000,
                    ttl_seconds=86400.0,
                    dimension=embed_gen.embedding_dim
                )
        else:
            _semantic_cache = SemanticCache(
                embedding_generator=embed_gen,
                default_similarity_threshold=0.90,
                max_entries=1000,
                ttl_seconds=86400.0,
                dimension=embed_gen.embedding_dim
            )
    return _semantic_cache

def get_hybrid_retriever() -> HybridRetriever:
    """Gets or initializes a HybridRetriever combining FAISS, BM25 indices, and CrossEncoder reranker."""
    return HybridRetriever(
        faiss_index=get_faiss_index(),
        bm25_index=get_bm25_index(),
        embedding_generator=get_embedding_generator(),
        reranker=get_reranker()
    )

def save_cache():
    """Saves the semantic cache to disk."""
    global _semantic_cache
    if _semantic_cache is not None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _semantic_cache.save(CACHE_DIR)

def save_indices():
    """Saves FAISS, BM25 indices and Semantic Cache to disk."""
    global _faiss_index, _bm25_index, _semantic_cache
    if _faiss_index is not None:
        FAISS_DIR.mkdir(parents=True, exist_ok=True)
        _faiss_index.save(FAISS_DIR)
    if _bm25_index is not None:
        BM25_DIR.mkdir(parents=True, exist_ok=True)
        _bm25_index.save(BM25_DIR)
    save_cache()

def save_faiss_index():
    """Alias to save_indices for backward compatibility."""
    save_indices()

def reset_cache():
    """Clears the semantic cache in memory and on disk."""
    global _semantic_cache
    if _semantic_cache is not None:
        _semantic_cache.clear(reset_stats=True)
        save_cache()

def reset_indices():
    """Resets FAISS, BM25 indices, and Semantic Cache in memory and on disk."""
    global _faiss_index, _bm25_index, _semantic_cache
    embed_gen = get_embedding_generator()
    _faiss_index = FAISSIndex(dimension=embed_gen.embedding_dim)
    _bm25_index = BM25Index()
    if _semantic_cache is not None:
        _semantic_cache.clear(reset_stats=True)
    
    # Save the cleared indices
    save_indices()

def reset_faiss_index():
    """Alias to reset_indices for backward compatibility."""
    reset_indices()
