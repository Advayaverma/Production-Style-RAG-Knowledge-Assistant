import os
import json
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss

class FAISSIndex:
    """A wrapper around FAISS to manage dense vector search and chunk metadata."""
    
    def __init__(self, dimension: int):
        """Initializes the FAISS index with the given vector dimension.
        
        Args:
            dimension: Dimension of the embedding vectors (e.g., 384 for MiniLM).
        """
        self.dimension = dimension
        # Use IndexFlatIP (Inner Product) for cosine similarity when vectors are normalized
        self.index = faiss.IndexFlatIP(dimension)
        # Dictionary mapping ID (int) -> chunk metadata (dict)
        self.metadata: Dict[int, Dict[str, Any]] = {}
        self.current_id = 0

    def add_chunks(self, chunks: List[Dict[str, Any]], embeddings: np.ndarray):
        """Adds chunks and their corresponding embeddings to the index.
        
        Args:
            chunks: A list of chunk dictionaries with metadata (text, page, document, etc.).
            embeddings: A numpy array of shape (num_chunks, dimension).
        """
        if not chunks:
            return
            
        assert len(chunks) == len(embeddings), "Mismatch between number of chunks and embeddings"
        
        # Ensure embeddings are float32
        embeddings_f32 = embeddings.astype(np.float32)
        
        # L2 normalize the embeddings so that Inner Product represents Cosine Similarity
        norms = np.linalg.norm(embeddings_f32, axis=1, keepdims=True)
        # Prevent division by zero
        norms = np.where(norms == 0, 1e-10, norms)
        normalized_embeddings = embeddings_f32 / norms
        
        # Add to FAISS
        self.index.add(normalized_embeddings)
        
        # Store metadata mapping
        for i, chunk in enumerate(chunks):
            self.metadata[self.current_id] = chunk
            self.current_id += 1

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """Queries the vector index for the top_k most similar chunks.
        
        Args:
            query_embedding: A numpy array of shape (dimension,) or (1, dimension).
            top_k: Number of nearest neighbors to retrieve.
            
        Returns:
            A list of tuples: (chunk_metadata, similarity_score).
            Similarity scores range from -1.0 to 1.0 (Cosine similarity).
        """
        if self.index.ntotal == 0:
            return []
            
        # Ensure 2D shape (1, dimension)
        if len(query_embedding.shape) == 1:
            query_embedding = np.expand_dims(query_embedding, axis=0)
            
        query_embedding_f32 = query_embedding.astype(np.float32)
        
        # L2 normalize the query
        norm = np.linalg.norm(query_embedding_f32, axis=1, keepdims=True)
        norm = np.where(norm == 0, 1e-10, norm)
        normalized_query = query_embedding_f32 / norm
        
        # Search index
        distances, indices = self.index.search(normalized_query, top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            # -1 represents no match found
            if idx == -1:
                continue
                
            chunk = self.metadata.get(int(idx))
            if chunk:
                results.append((chunk, float(dist)))
                
        return results

    def remove_document(self, filename: str) -> int:
        """Removes all chunks associated with a given document filename and rebuilds the index.
        
        Args:
            filename: Name of the document to remove.
            
        Returns:
            The number of removed chunks.
        """
        remaining_items = [(idx, chunk) for idx, chunk in self.metadata.items() if chunk.get("document") != filename]
        removed_count = len(self.metadata) - len(remaining_items)
        if removed_count == 0:
            return 0
            
        # Reconstruct vectors for remaining items
        if len(remaining_items) > 0 and self.index.ntotal > 0:
            remaining_vectors = np.array([self.index.reconstruct(int(idx)) for idx, _ in remaining_items], dtype=np.float32)
            new_index = faiss.IndexFlatIP(self.dimension)
            new_index.add(remaining_vectors)
            new_metadata = {}
            for new_id, (_, chunk) in enumerate(remaining_items):
                new_metadata[new_id] = chunk
            self.index = new_index
            self.metadata = new_metadata
            self.current_id = len(remaining_items)
        else:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.metadata = {}
            self.current_id = 0
            
        return removed_count

    def save(self, directory: str | os.PathLike):
        """Persists the FAISS index and metadata to the specified directory.
        
        Args:
            directory: Path to the directory where files will be stored.
        """
        dir_path = os.path.abspath(directory)
        os.makedirs(dir_path, exist_ok=True)
        
        index_path = os.path.join(dir_path, "index.faiss")
        meta_path = os.path.join(dir_path, "metadata.json")
        
        # Write FAISS index
        faiss.write_index(self.index, index_path)
        
        # Write metadata mapping (JSON key must be string, will convert to int on load)
        state = {
            "dimension": self.dimension,
            "current_id": self.current_id,
            "metadata": {str(k): v for k, v in self.metadata.items()}
        }
        
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, directory: str | os.PathLike) -> "FAISSIndex":
        """Loads a persisted FAISS index and metadata from the specified directory.
        
        Args:
            directory: Path to the directory containing index.faiss and metadata.json.
            
        Returns:
            An initialized FAISSIndex instance.
        """
        dir_path = os.path.abspath(directory)
        index_path = os.path.join(dir_path, "index.faiss")
        meta_path = os.path.join(dir_path, "metadata.json")
        
        if not os.path.exists(index_path) or not os.path.exists(meta_path):
            raise FileNotFoundError(f"FAISS index files not found in: {dir_path}")
            
        # Load metadata state
        with open(meta_path, "r", encoding="utf-8") as f:
            state = json.load(f)
            
        # Create instance
        instance = cls(dimension=state["dimension"])
        instance.current_id = state["current_id"]
        instance.metadata = {int(k): v for k, v in state["metadata"].items()}
        
        # Load index
        instance.index = faiss.read_index(index_path)
        
        return instance
