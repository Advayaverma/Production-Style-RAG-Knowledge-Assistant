from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer

class EmbeddingGenerator:
    """Generates embeddings using sentence-transformers models."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initializes the SentenceTransformer model.
        
        Args:
            model_name: Name of the HuggingFace model. Defaults to 'all-MiniLM-L6-v2'.
        """
        self.model_name = model_name
        # The model is loaded lazily on first access or explicitly here
        self.model = SentenceTransformer(model_name)

    def generate(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Generates dense vector embeddings for the input text(s).
        
        Args:
            texts: A single string or a list of strings to embed.
            
        Returns:
            A numpy array representing the embedding(s).
            If input was a single string, returns a 1D array of shape (dimension,).
            If input was a list, returns a 2D array of shape (num_texts, dimension).
        """
        # sentence-transformers returns numpy array by default
        return self.model.encode(texts, convert_to_numpy=True)

    @property
    def embedding_dim(self) -> int:
        """Returns the dimension of the embedding vectors."""
        # Typically 384 for all-MiniLM-L6-v2
        return self.model.get_embedding_dimension()
