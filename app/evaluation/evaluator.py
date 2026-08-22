import time
from typing import List, Dict, Any, Optional, Union, Tuple
from app.retrieval.hybrid_search import HybridRetriever
from app.evaluation.dataset import EvaluationDataset, EvaluationQuery
from app.evaluation.metrics import (
    QueryEvaluationResult,
    EvaluationSummary,
    evaluate_query,
    aggregate_query_evaluations
)

DEFAULT_STRATEGIES = [
    "dense",
    "sparse",
    "hybrid_rrf",
    "hybrid_weighted",
    "dense_reranked",
    "sparse_reranked",
    "hybrid_reranked"
]

class RetrievalEvaluator:
    """Evaluation engine to run benchmark datasets against HybridRetriever
    and measure Information Retrieval (IR) metrics & latencies across strategies.
    """

    def __init__(self, retriever: HybridRetriever):
        """Initializes the evaluator with a HybridRetriever instance.
        
        Args:
            retriever: Configured HybridRetriever with FAISS, BM25, and optional Reranker.
        """
        self.retriever = retriever

    def _execute_search_for_strategy(
        self,
        strategy: str,
        query: str,
        top_k: int = 10,
        alpha: float = 0.5,
        rerank_candidates_k: int = 20
    ) -> Tuple[List[Tuple[Dict[str, Any], float]], float]:
        """Executes a search using the requested retrieval strategy and measures latency in milliseconds."""
        start_time = time.perf_counter()
        
        if strategy == "dense":
            results = self.retriever.search(query=query, top_k=top_k, mode="dense", rerank=False)
        elif strategy == "sparse":
            results = self.retriever.search(query=query, top_k=top_k, mode="sparse", rerank=False)
        elif strategy == "hybrid_rrf":
            results = self.retriever.search(query=query, top_k=top_k, mode="hybrid", fusion_strategy="rrf", rerank=False)
        elif strategy == "hybrid_weighted":
            results = self.retriever.search(query=query, top_k=top_k, mode="hybrid", fusion_strategy="weighted", alpha=alpha, rerank=False)
        elif strategy == "dense_reranked":
            results = self.retriever.search(
                query=query, top_k=top_k, mode="dense", rerank=True, rerank_candidates_k=rerank_candidates_k
            )
        elif strategy == "sparse_reranked":
            results = self.retriever.search(
                query=query, top_k=top_k, mode="sparse", rerank=True, rerank_candidates_k=rerank_candidates_k
            )
        elif strategy == "hybrid_reranked":
            results = self.retriever.search(
                query=query, top_k=top_k, mode="hybrid", fusion_strategy="rrf", rerank=True, rerank_candidates_k=rerank_candidates_k
            )
        else:
            raise ValueError(f"Unknown retrieval strategy '{strategy}'. Supported: {DEFAULT_STRATEGIES}")
            
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return results, elapsed_ms

    def evaluate_strategy(
        self,
        dataset: EvaluationDataset,
        strategy: str,
        top_k: int = 10,
        k_list: List[int] = [1, 3, 5, 10],
        alpha: float = 0.5,
        rerank_candidates_k: int = 20,
        match_key: str = "document"
    ) -> EvaluationSummary:
        """Evaluates a single retrieval strategy on an entire dataset.
        
        Args:
            dataset: EvaluationDataset containing query test cases.
            strategy: One of DEFAULT_STRATEGIES.
            top_k: Number of retrieved results per query.
            k_list: Cutoff ranks for metric computation.
            alpha: Weight for dense score in weighted fusion.
            rerank_candidates_k: First-stage pool size for reranking.
            match_key: Metadata field to extract from retrieved chunk ('document', 'id', 'chunk_index', etc.).
            
        Returns:
            EvaluationSummary with aggregated metrics and per-query details.
        """
        query_results: List[QueryEvaluationResult] = []
        
        for eq in dataset.queries:
            results, latency_ms = self._execute_search_for_strategy(
                strategy=strategy,
                query=eq.query,
                top_k=top_k,
                alpha=alpha,
                rerank_candidates_k=rerank_candidates_k
            )
            
            # Extract document identifiers from retrieved chunk dicts
            retrieved_ids = [str(chunk.get(match_key, "")) for chunk, _ in results]
            
            relevance_map = eq.get_relevance_map()
            
            q_res = evaluate_query(
                query_id=eq.query_id,
                query=eq.query,
                retrieved_ids=retrieved_ids,
                relevance=relevance_map,
                k_list=k_list,
                latency_ms=latency_ms
            )
            query_results.append(q_res)
            
        return aggregate_query_evaluations(
            strategy_name=strategy,
            query_results=query_results,
            k_list=k_list
        )

    def evaluate_all(
        self,
        dataset: EvaluationDataset,
        strategies: Optional[List[str]] = None,
        top_k: int = 10,
        k_list: List[int] = [1, 3, 5, 10],
        alpha: float = 0.5,
        rerank_candidates_k: int = 20,
        match_key: str = "document"
    ) -> Dict[str, EvaluationSummary]:
        """Evaluates multiple retrieval strategies and returns a dictionary of summaries."""
        if strategies is None:
            # If reranker is not configured on the retriever, filter out reranked strategies
            if self.retriever.reranker is None:
                strategies = [s for s in DEFAULT_STRATEGIES if "reranked" not in s]
            else:
                strategies = list(DEFAULT_STRATEGIES)
                
        summaries: Dict[str, EvaluationSummary] = {}
        for strat in strategies:
            summaries[strat] = self.evaluate_strategy(
                dataset=dataset,
                strategy=strat,
                top_k=top_k,
                k_list=k_list,
                alpha=alpha,
                rerank_candidates_k=rerank_candidates_k,
                match_key=match_key
            )
        return summaries

    @staticmethod
    def generate_markdown_table(
        summaries: Dict[str, EvaluationSummary],
        k_primary: int = 5,
        k_max: int = 10
    ) -> str:
        """Generates a GitHub-flavored Markdown comparison table across evaluated strategies."""
        headers = [
            "Retrieval Strategy",
            f"Recall@{k_primary}",
            f"Recall@{k_max}",
            f"Precision@{k_primary}",
            f"Hit Rate@{k_primary}",
            f"MRR@{k_max}",
            f"NDCG@{k_max}",
            f"MAP@{k_max}",
            "Avg Latency (ms)",
            "P95 (ms)"
        ]
        
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |"
        ]
        
        for name, summ in summaries.items():
            r_k = f"{summ.recall.get(k_primary, 0.0):.4f}"
            r_max = f"{summ.recall.get(k_max, 0.0):.4f}"
            p_k = f"{summ.precision.get(k_primary, 0.0):.4f}"
            h_k = f"{summ.hit_rate.get(k_primary, 0.0):.4f}"
            mrr_val = f"{summ.mrr.get(k_max, 0.0):.4f}"
            ndcg_val = f"{summ.ndcg.get(k_max, 0.0):.4f}"
            map_val = f"{summ.map_score.get(k_max, 0.0):.4f}"
            lat = f"{summ.avg_latency_ms:.2f}"
            p95 = f"{summ.p95_latency_ms:.2f}"
            
            row = [
                f"**{name}**",
                r_k,
                r_max,
                p_k,
                h_k,
                mrr_val,
                ndcg_val,
                map_val,
                lat,
                p95
            ]
            lines.append("| " + " | ".join(row) + " |")
            
        return "\n".join(lines)

    @staticmethod
    def generate_ascii_table(
        summaries: Dict[str, EvaluationSummary],
        k_primary: int = 5,
        k_max: int = 10
    ) -> str:
        """Generates a clean ASCII table for console outputs."""
        col_names = [
            ("Strategy", 18),
            (f"Recall@{k_primary}", 10),
            (f"Prec@{k_primary}", 10),
            (f"Hit@{k_primary}", 10),
            (f"MRR@{k_max}", 10),
            (f"NDCG@{k_max}", 10),
            (f"MAP@{k_max}", 10),
            ("Lat(ms)", 10)
        ]
        
        header_str = " | ".join(f"{name:<{w}}" for name, w in col_names)
        divider_str = "-+-".join("-" * w for _, w in col_names)
        
        rows = [header_str, divider_str]
        
        for name, summ in summaries.items():
            r_k = f"{summ.recall.get(k_primary, 0.0):.4f}"
            p_k = f"{summ.precision.get(k_primary, 0.0):.4f}"
            h_k = f"{summ.hit_rate.get(k_primary, 0.0):.4f}"
            mrr_val = f"{summ.mrr.get(k_max, 0.0):.4f}"
            ndcg_val = f"{summ.ndcg.get(k_max, 0.0):.4f}"
            map_val = f"{summ.map_score.get(k_max, 0.0):.4f}"
            lat = f"{summ.avg_latency_ms:.1f}"
            
            row_vals = [
                f"{name:<18}",
                f"{r_k:<10}",
                f"{p_k:<10}",
                f"{h_k:<10}",
                f"{mrr_val:<10}",
                f"{ndcg_val:<10}",
                f"{map_val:<10}",
                f"{lat:<10}"
            ]
            rows.append(" | ".join(row_vals))
            
        return "\n".join(rows)

    @staticmethod
    def compare_strategies_head_to_head(
        summary_a: EvaluationSummary,
        summary_b: EvaluationSummary,
        metric: str = "ndcg",
        k: int = 10
    ) -> Dict[str, Any]:
        """Calculates win/loss/tie statistics between two strategies on the same query dataset."""
        wins_a = 0
        wins_b = 0
        ties = 0
        query_comparisons = []
        
        # Build query map for strategy B
        b_map = {q.query_id: q for q in summary_b.query_results}
        
        for qa in summary_a.query_results:
            qb = b_map.get(qa.query_id)
            if not qb:
                continue
                
            val_a = getattr(qa, metric, {}).get(k, 0.0) if hasattr(qa, metric) else 0.0
            val_b = getattr(qb, metric, {}).get(k, 0.0) if hasattr(qb, metric) else 0.0
            
            diff = round(val_a - val_b, 4)
            if diff > 0.0001:
                wins_a += 1
                winner = summary_a.strategy_name
            elif diff < -0.0001:
                wins_b += 1
                winner = summary_b.strategy_name
            else:
                ties += 1
                winner = "tie"
                
            query_comparisons.append({
                "query_id": qa.query_id,
                "query": qa.query,
                f"{summary_a.strategy_name}_{metric}": val_a,
                f"{summary_b.strategy_name}_{metric}": val_b,
                "winner": winner,
                "delta": diff
            })
            
        return {
            "strategy_a": summary_a.strategy_name,
            "strategy_b": summary_b.strategy_name,
            "metric": f"{metric}@{k}",
            "wins_a": wins_a,
            "wins_b": wins_b,
            "ties": ties,
            "queries": query_comparisons
        }
