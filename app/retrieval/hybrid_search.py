import numpy as np
from typing import List, Dict, Any, Tuple, Literal, Optional
from app.retrieval.vector_search import FAISSIndex
from app.retrieval.bm25_search import BM25Index
from app.ingestion.embeddings import EmbeddingGenerator

def _chunk_identifier(chunk: Dict[str, Any]) -> str:
    """Generates a unique identifier string for a document chunk."""
    doc = chunk.get("document", "")
    page = chunk.get("page", 0)
    idx = chunk.get("chunk_index", "")
    text = chunk.get("text", "")
    return f"{doc}::p{page}::idx{idx}::{hash(text)}"

class HybridRetriever:
    """Combines dense semantic vector retrieval (FAISS) and sparse keyword retrieval (BM25)

    Supports Reciprocal Rank Fusion (RRF) and Alpha-Weighted Score Normalization fusion.
    """

    def __init__(
        self,
        faiss_index: FAISSIndex,
        bm25_index: BM25Index,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        default_rrf_k: int = 60
    ):
        """Initializes the HybridRetriever.
        
        Args:
            faiss_index: FAISSIndex instance for dense embeddings.
            bm25_index: BM25Index instance for sparse keyword search.
            embedding_generator: EmbeddingGenerator instance for query vectorization.
            default_rrf_k: Ranking constant for Reciprocal Rank Fusion (standard is 60).
        """
        self.faiss_index = faiss_index
        self.bm25_index = bm25_index
        self.embedding_generator = embedding_generator
        self.default_rrf_k = default_rrf_k

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
        fusion_strategy: Literal["rrf", "weighted"] = "rrf",
        alpha: float = 0.5,
        dense_candidates_k: int = 20,
        sparse_candidates_k: int = 20
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Retrieves and ranks relevant chunks for a user query.
        
        Args:
            query: The user query string.
            top_k: Number of final ranked results to return.
            mode: Retrieval mode - 'hybrid' (both), 'dense' (FAISS only), or 'sparse' (BM25 only).
            fusion_strategy: 'rrf' (Reciprocal Rank Fusion) or 'weighted' (score normalization).
            alpha: Weight for dense score in weighted fusion (0.0 = pure sparse, 1.0 = pure dense).
            dense_candidates_k: Candidate pool size retrieved from dense index for fusion.
            sparse_candidates_k: Candidate pool size retrieved from sparse index for fusion.
            
        Returns:
            A list of tuples: (chunk_metadata, fused_score).
        """
        if not query.strip():
            return []

        # Pure Dense mode
        if mode == "dense":
            if self.embedding_generator is None:
                raise ValueError("EmbeddingGenerator is required for dense vector search.")
            query_vector = self.embedding_generator.generate(query)
            return self.faiss_index.search(query_vector, top_k=top_k)

        # Pure Sparse mode
        if mode == "sparse":
            return self.bm25_index.search(query, top_k=top_k)

        # Hybrid mode: Retrieve candidates from both sources
        dense_results: List[Tuple[Dict[str, Any], float]] = []
        if self.faiss_index.index.ntotal > 0 and self.embedding_generator is not None:
            query_vector = self.embedding_generator.generate(query)
            dense_results = self.faiss_index.search(query_vector, top_k=dense_candidates_k)

        sparse_results: List[Tuple[Dict[str, Any], float]] = []
        if self.bm25_index.corpus_size > 0:
            sparse_results = self.bm25_index.search(query, top_k=sparse_candidates_k)

        # If one retriever returned empty, fallback to the other
        if not dense_results and not sparse_results:
            return []
        if not dense_results:
            return sparse_results[:top_k]
        if not sparse_results:
            return dense_results[:top_k]

        # Combine results using chosen fusion strategy
        if fusion_strategy == "rrf":
            return self._reciprocal_rank_fusion(
                dense_results=dense_results,
                sparse_results=sparse_results,
                top_k=top_k,
                rrf_k=self.default_rrf_k
            )
        else:
            return self._weighted_score_fusion(
                dense_results=dense_results,
                sparse_results=sparse_results,
                top_k=top_k,
                alpha=alpha
            )

    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Tuple[Dict[str, Any], float]],
        sparse_results: List[Tuple[Dict[str, Any], float]],
        top_k: int,
        rrf_k: int = 60
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Applies Reciprocal Rank Fusion (RRF) to combine rank lists."""
        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}

        # Process dense ranking
        for rank, (chunk, _) in enumerate(dense_results, start=1):
            key = _chunk_identifier(chunk)
            chunk_map[key] = chunk
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (rrf_k + rank))

        # Process sparse ranking
        for rank, (chunk, _) in enumerate(sparse_results, start=1):
            key = _chunk_identifier(chunk)
            chunk_map[key] = chunk
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (rrf_k + rank))

        # Sort by RRF score descending
        sorted_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)[:top_k]
        
        return [(chunk_map[k], rrf_scores[k]) for k in sorted_keys]

    def _weighted_score_fusion(
        self,
        dense_results: List[Tuple[Dict[str, Any], float]],
        sparse_results: List[Tuple[Dict[str, Any], float]],
        top_k: int,
        alpha: float = 0.5
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Applies Min-Max normalized weighted score fusion."""
        chunk_map: Dict[str, Dict[str, Any]] = {}
        dense_score_map: Dict[str, float] = {}
        sparse_score_map: Dict[str, float] = {}

        # Collect raw dense scores
        for chunk, score in dense_results:
            key = _chunk_identifier(chunk)
            chunk_map[key] = chunk
            dense_score_map[key] = score

        # Collect raw sparse scores
        for chunk, score in sparse_results:
            key = _chunk_identifier(chunk)
            chunk_map[key] = chunk
            sparse_score_map[key] = score

        # Min-Max normalize dense scores
        norm_dense: Dict[str, float] = {}
        if dense_score_map:
            min_d = min(dense_score_map.values())
            max_d = max(dense_score_map.values())
            diff_d = max_d - min_d
            for k, val in dense_score_map.items():
                norm_dense[k] = (val - min_d) / diff_d if diff_d > 0 else 1.0

        # Min-Max normalize sparse scores
        norm_sparse: Dict[str, float] = {}
        if sparse_score_map:
            min_s = min(sparse_score_map.values())
            max_s = max(sparse_score_map.values())
            diff_s = max_s - min_s
            for k, val in sparse_score_map.items():
                norm_sparse[k] = (val - min_s) / diff_s if diff_s > 0 else 1.0

        # Compute weighted sum
        all_keys = set(dense_score_map.keys()).union(set(sparse_score_map.keys()))
        fused_scores: Dict[str, float] = {}
        for k in all_keys:
            d_val = norm_dense.get(k, 0.0)
            s_val = norm_sparse.get(k, 0.0)
            fused_scores[k] = alpha * d_val + (1.0 - alpha) * s_val

        # Sort descending
        sorted_keys = sorted(all_keys, key=lambda k: fused_scores[k], reverse=True)[:top_k]
        
        return [(chunk_map[k], fused_scores[k]) for k in sorted_keys]
