import os
from pathlib import Path
from app.ingestion.embeddings import EmbeddingGenerator
from app.retrieval.vector_search import FAISSIndex
from app.retrieval.bm25_search import BM25Index
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker

# Directories for index storage
DATA_DIR = Path("data")
FAISS_DIR = DATA_DIR / "faiss_index"
BM25_DIR = DATA_DIR / "bm25_index"

# Singletons initialized on demand
_embed_gen = None
_faiss_index = None
_bm25_index = None
_reranker = None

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

def get_hybrid_retriever() -> HybridRetriever:
    """Gets or initializes a HybridRetriever combining FAISS, BM25 indices, and CrossEncoder reranker."""
    return HybridRetriever(
        faiss_index=get_faiss_index(),
        bm25_index=get_bm25_index(),
        embedding_generator=get_embedding_generator(),
        reranker=get_reranker()
    )

def save_indices():
    """Saves both the FAISS index and BM25 index to disk."""
    global _faiss_index, _bm25_index
    if _faiss_index is not None:
        FAISS_DIR.mkdir(parents=True, exist_ok=True)
        _faiss_index.save(FAISS_DIR)
    if _bm25_index is not None:
        BM25_DIR.mkdir(parents=True, exist_ok=True)
        _bm25_index.save(BM25_DIR)

def save_faiss_index():
    """Alias to save_indices for backward compatibility."""
    save_indices()

def reset_indices():
    """Resets both FAISS and BM25 indices in memory and on disk."""
    global _faiss_index, _bm25_index
    embed_gen = get_embedding_generator()
    _faiss_index = FAISSIndex(dimension=embed_gen.embedding_dim)
    _bm25_index = BM25Index()
    
    # Save the cleared indices
    save_indices()

def reset_faiss_index():
    """Alias to reset_indices for backward compatibility."""
    reset_indices()
