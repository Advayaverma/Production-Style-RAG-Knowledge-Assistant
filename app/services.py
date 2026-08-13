import os
from pathlib import Path
from app.ingestion.embeddings import EmbeddingGenerator
from app.retrieval.vector_search import FAISSIndex

# Directory for index storage
DATA_DIR = Path("data")
INDEX_DIR = DATA_DIR / "faiss_index"

# Singletons initialized on demand
_embed_gen = None
_faiss_index = None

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
        if INDEX_DIR.exists() and (INDEX_DIR / "index.faiss").exists() and (INDEX_DIR / "metadata.json").exists():
            _faiss_index = FAISSIndex.load(INDEX_DIR)
        else:
            # Initialize empty index with the right dimensions (typically 384)
            embed_gen = get_embedding_generator()
            _faiss_index = FAISSIndex(dimension=embed_gen.embedding_dim)
    return _faiss_index

def save_faiss_index():
    """Saves the current state of the global FAISS index to disk."""
    global _faiss_index
    if _faiss_index is not None:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        _faiss_index.save(INDEX_DIR)

def reset_faiss_index():
    """Resets the global index in memory and on disk (useful for testing or clearing)."""
    global _faiss_index
    embed_gen = get_embedding_generator()
    _faiss_index = FAISSIndex(dimension=embed_gen.embedding_dim)
    
    # Save the cleared index
    save_faiss_index()
