from typing import List, Dict, Any, Tuple, Union, Optional
from sentence_transformers import CrossEncoder

class CrossEncoderReranker:
    """Reranks retrieved candidate chunks using a cross-encoder model for fine-grained query-passage relevance scoring."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: Optional[str] = None):
        """Initializes the CrossEncoder model.
        
        Args:
            model_name: HuggingFace model name for the cross-encoder.
            device: Computing device ('cpu', 'cuda', etc.).
        """
        self.model_name = model_name
        self.model = CrossEncoder(model_name, device=device)

    def rerank(
        self,
        query: str,
        candidates: Union[List[Tuple[Dict[str, Any], float]], List[Dict[str, Any]]],
        top_k: Optional[int] = None
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Computes cross-encoder relevance scores for query-passage pairs and sorts by score descending.
        
        Args:
            query: The user query string.
            candidates: List of chunk metadata dicts or (chunk_dict, score) tuples.
            top_k: Optional number of top results to return. If None, returns all reranked candidates.
            
        Returns:
            List of tuples: (chunk_metadata, rerank_score) sorted descending by rerank_score.
        """
        if not query.strip() or not candidates:
            return []

        # Extract chunk dicts if tuples were passed
        chunks: List[Dict[str, Any]] = [
            cand[0] if isinstance(cand, tuple) else cand
            for cand in candidates
        ]

        # Form (query, passage_text) pairs
        pairs = [(query, chunk.get("text", "")) for chunk in chunks]

        # Compute cross-encoder relevance scores
        scores = self.model.predict(pairs)

        # Pair chunks with float scores and sort descending
        reranked = [
            (chunk, float(score))
            for chunk, score in zip(chunks, scores)
        ]
        reranked.sort(key=lambda item: item[1], reverse=True)

        if top_k is not None:
            return reranked[:top_k]
        return reranked
