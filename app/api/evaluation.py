from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from app.services import get_hybrid_retriever, get_semantic_cache
from app.evaluation.metrics import evaluate_query, QueryEvaluationResult
from app.evaluation.dataset import EvaluationQuery, EvaluationDataset
from app.evaluation.evaluator import RetrievalEvaluator, DEFAULT_STRATEGIES
from app.evaluation.benchmark_suite import (
    BenchmarkSuite,
    create_comprehensive_benchmark_dataset,
    BENCHMARK_ARCHETYPES
)

router = APIRouter()

class CalculateMetricsRequest(BaseModel):
    query_id: str = Field("q1", description="Identifier for the query.")
    query: str = Field("sample query", description="The query string.")
    retrieved_ids: List[str] = Field(..., description="Ranked list of retrieved document/chunk IDs.")
    relevant_ids: List[str] = Field(default_factory=list, description="Ground truth relevant IDs.")
    relevance_scores: Dict[str, float] = Field(default_factory=dict, description="Optional graded relevance map.")
    k_list: List[int] = Field(default=[1, 3, 5, 10], description="Cutoff ranks for metric calculation.")


class EvaluationRunRequest(BaseModel):
    queries: Optional[List[EvaluationQuery]] = Field(
        None,
        description="Optional custom list of evaluation test queries. If omitted, the default built-in benchmark dataset is used."
    )
    strategies: Optional[List[str]] = Field(
        None,
        description=f"List of strategies to evaluate. Supported options: {DEFAULT_STRATEGIES}"
    )
    top_k: int = Field(10, ge=1, le=50, description="Number of results retrieved per query.")
    k_list: List[int] = Field(default=[1, 3, 5, 10], description="Evaluation cutoff thresholds.")
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="Alpha weight for weighted score fusion.")
    rerank_candidates_k: int = Field(20, ge=1, le=100, description="Candidate pool size before reranking.")
    match_key: str = Field("document", description="Chunk field used for ground truth matching ('document', 'text', etc.).")


class EvaluationRunResponse(BaseModel):
    dataset_name: str
    total_queries: int
    markdown_table: str
    summaries: Dict[str, Any]
    comparison_versus_dense: Optional[Dict[str, Any]] = None


@router.post("/calculate")
async def calculate_metrics(request: CalculateMetricsRequest):
    """Calculates all IR metrics (Recall@K, Precision@K, HitRate@K, MRR@K, NDCG@K, MAP@K) for a single query."""
    relevance = request.relevance_scores if request.relevance_scores else request.relevant_ids
    result = evaluate_query(
        query_id=request.query_id,
        query=request.query,
        retrieved_ids=request.retrieved_ids,
        relevance=relevance,
        k_list=request.k_list
    )
    return result.to_dict()


@router.get("/benchmark-sample")
async def get_sample_benchmark_dataset():
    """Returns the default benchmark dataset containing multi-category evaluation queries."""
    dataset = EvaluationDataset.create_sample_dataset()
    return dataset.model_dump()


@router.post("/run", response_model=EvaluationRunResponse)
async def run_evaluation_benchmark(request: EvaluationRunRequest):
    """Runs a multi-strategy retrieval evaluation benchmark against the active index
    and returns aggregated metrics, latencies, and comparison tables.
    """
    try:
        retriever = get_hybrid_retriever()
        evaluator = RetrievalEvaluator(retriever=retriever)
        
        # Prepare evaluation dataset
        if request.queries and len(request.queries) > 0:
            dataset = EvaluationDataset(
                name="Custom User Benchmark",
                description="User-submitted evaluation test set",
                queries=request.queries
            )
        else:
            dataset = EvaluationDataset.create_sample_dataset()
            
        # Run multi-strategy evaluation
        summaries = evaluator.evaluate_all(
            dataset=dataset,
            strategies=request.strategies,
            top_k=request.top_k,
            k_list=request.k_list,
            alpha=request.alpha,
            rerank_candidates_k=request.rerank_candidates_k,
            match_key=request.match_key
        )
        
        # Generate markdown table summary
        k_primary = 5 if 5 in request.k_list else request.k_list[0]
        k_max = max(request.k_list) if request.k_list else 10
        markdown_table = evaluator.generate_markdown_table(summaries, k_primary=k_primary, k_max=k_max)
        
        # Optional head-to-head comparison: Hybrid Reranked vs Dense
        head_to_head = None
        if "hybrid_reranked" in summaries and "dense" in summaries:
            head_to_head = evaluator.compare_strategies_head_to_head(
                summary_a=summaries["hybrid_reranked"],
                summary_b=summaries["dense"],
                metric="ndcg",
                k=k_max
            )
        elif "hybrid_rrf" in summaries and "dense" in summaries:
            head_to_head = evaluator.compare_strategies_head_to_head(
                summary_a=summaries["hybrid_rrf"],
                summary_b=summaries["dense"],
                metric="ndcg",
                k=k_max
            )
            
        serialized_summaries = {name: s.to_dict() for name, s in summaries.items()}
        
        return EvaluationRunResponse(
            dataset_name=dataset.name,
            total_queries=len(dataset),
            markdown_table=markdown_table,
            summaries=serialized_summaries,
            comparison_versus_dense=head_to_head
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


@router.get("/archetypes")
async def get_benchmark_archetypes():
    """Returns available query archetype definitions and description metadata."""
    return {
        "archetypes": BENCHMARK_ARCHETYPES,
        "sample_dataset": create_comprehensive_benchmark_dataset().model_dump()
    }


@router.post("/comprehensive-benchmark")
async def run_comprehensive_benchmark(request: EvaluationRunRequest):
    """Runs the deep latency percentile, multi-archetype, and cache acceleration benchmark suite."""
    try:
        retriever = get_hybrid_retriever()
        cache = get_semantic_cache()
        suite = BenchmarkSuite(retriever=retriever, semantic_cache=cache)
        
        dataset = None
        if request.queries and len(request.queries) > 0:
            dataset = EvaluationDataset(
                name="Custom Benchmark Set",
                description="User submitted queries",
                queries=request.queries
            )
            
        results = suite.run_full_benchmark(
            dataset=dataset,
            strategies=request.strategies,
            top_k=request.top_k,
            k_list=request.k_list,
            alpha=request.alpha,
            rerank_candidates_k=request.rerank_candidates_k,
            match_key=request.match_key
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comprehensive benchmark failed: {str(e)}")

