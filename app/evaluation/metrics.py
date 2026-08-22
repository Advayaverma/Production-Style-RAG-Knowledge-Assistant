import math
from typing import List, Set, Dict, Any, Union, Optional
from dataclasses import dataclass, field, asdict

def calculate_recall_at_k(
    retrieved_ids: List[str],
    relevant_ids: Union[Set[str], List[str]],
    k: int
) -> float:
    """Calculates Recall@K: proportion of relevant items retrieved in top-K out of all relevant items.
    
    Args:
        retrieved_ids: Ranked list of retrieved item IDs.
        relevant_ids: Ground-truth set or list of relevant item IDs.
        k: Cutoff rank (must be >= 1).
        
    Returns:
        Recall@K as a float between 0.0 and 1.0.
    """
    if k <= 0 or not relevant_ids:
        return 0.0
    
    target_set = set(relevant_ids)
    if not target_set:
        return 0.0
        
    top_k_retrieved = retrieved_ids[:k]
    hits = sum(1 for item in top_k_retrieved if item in target_set)
    return float(hits / len(target_set))


def calculate_precision_at_k(
    retrieved_ids: List[str],
    relevant_ids: Union[Set[str], List[str]],
    k: int
) -> float:
    """Calculates Precision@K: proportion of retrieved items in top-K that are relevant.
    
    Args:
        retrieved_ids: Ranked list of retrieved item IDs.
        relevant_ids: Ground-truth set or list of relevant item IDs.
        k: Cutoff rank (must be >= 1).
        
    Returns:
        Precision@K as a float between 0.0 and 1.0.
    """
    if k <= 0:
        return 0.0
        
    target_set = set(relevant_ids)
    if not target_set:
        return 0.0
        
    top_k_retrieved = retrieved_ids[:k]
    hits = sum(1 for item in top_k_retrieved if item in target_set)
    return float(hits / k)


def calculate_hit_rate_at_k(
    retrieved_ids: List[str],
    relevant_ids: Union[Set[str], List[str]],
    k: int
) -> float:
    """Calculates Hit Rate@K (Success@K): 1.0 if at least one relevant item is in top-K, else 0.0.
    
    Args:
        retrieved_ids: Ranked list of retrieved item IDs.
        relevant_ids: Ground-truth set or list of relevant item IDs.
        k: Cutoff rank (must be >= 1).
        
    Returns:
        1.0 if hit exists, 0.0 otherwise.
    """
    if k <= 0 or not relevant_ids:
        return 0.0
        
    target_set = set(relevant_ids)
    top_k_retrieved = retrieved_ids[:k]
    for item in top_k_retrieved:
        if item in target_set:
            return 1.0
    return 0.0


def calculate_mrr_at_k(
    retrieved_ids: List[str],
    relevant_ids: Union[Set[str], List[str]],
    k: int
) -> float:
    """Calculates Reciprocal Rank@K (RR@K): 1/rank of the first relevant item in top-K.
    
    Args:
        retrieved_ids: Ranked list of retrieved item IDs.
        relevant_ids: Ground-truth set or list of relevant item IDs.
        k: Cutoff rank (must be >= 1).
        
    Returns:
        Reciprocal rank float between 0.0 and 1.0.
    """
    if k <= 0 or not relevant_ids:
        return 0.0
        
    target_set = set(relevant_ids)
    top_k_retrieved = retrieved_ids[:k]
    for rank_idx, item in enumerate(top_k_retrieved, start=1):
        if item in target_set:
            return float(1.0 / rank_idx)
    return 0.0


def calculate_map_at_k(
    retrieved_ids: List[str],
    relevant_ids: Union[Set[str], List[str]],
    k: int
) -> float:
    """Calculates Average Precision@K (AP@K): mean of Precision@i for ranks i where a relevant item is found.
    
    Args:
        retrieved_ids: Ranked list of retrieved item IDs.
        relevant_ids: Ground-truth set or list of relevant item IDs.
        k: Cutoff rank (must be >= 1).
        
    Returns:
        Average Precision@K as a float between 0.0 and 1.0.
    """
    if k <= 0 or not relevant_ids:
        return 0.0
        
    target_set = set(relevant_ids)
    if not target_set:
        return 0.0
        
    top_k_retrieved = retrieved_ids[:k]
    running_hits = 0
    precisions_sum = 0.0
    
    for rank_idx, item in enumerate(top_k_retrieved, start=1):
        if item in target_set:
            running_hits += 1
            precisions_sum += running_hits / rank_idx
            
    denominator = min(k, len(target_set))
    return float(precisions_sum / denominator) if denominator > 0 else 0.0


def calculate_dcg_at_k(
    retrieved_ids: List[str],
    relevance_scores: Dict[str, float],
    k: int,
    gain_formula: str = "exp"
) -> float:
    """Calculates Discounted Cumulative Gain at K (DCG@K).
    
    Args:
        retrieved_ids: Ranked list of retrieved item IDs.
        relevance_scores: Mapping from item ID to relevance score/grade (e.g., 0, 1, 2, 3).
        k: Cutoff rank.
        gain_formula: 'exp' for (2^rel - 1) / log2(i+1), or 'linear' for rel / log2(i+1).
        
    Returns:
        DCG@K float value.
    """
    if k <= 0 or not retrieved_ids or not relevance_scores:
        return 0.0
        
    top_k_retrieved = retrieved_ids[:k]
    dcg = 0.0
    
    for rank_idx, item in enumerate(top_k_retrieved, start=1):
        rel = float(relevance_scores.get(item, 0.0))
        if rel <= 0:
            continue
            
        discount = math.log2(rank_idx + 1)
        if gain_formula == "exp":
            gain = (2.0 ** rel) - 1.0
        else:
            gain = rel
            
        dcg += gain / discount
        
    return dcg


def calculate_ndcg_at_k(
    retrieved_ids: List[str],
    relevance: Union[Set[str], List[str], Dict[str, float]],
    k: int,
    gain_formula: str = "exp"
) -> float:
    """Calculates Normalized Discounted Cumulative Gain at K (NDCG@K).
    
    Supports both binary relevance (list/set of relevant IDs with score 1.0)
    and graded relevance (dict mapping ID to numerical score >= 0).
    
    Args:
        retrieved_ids: Ranked list of retrieved item IDs.
        relevance: Either a dict mapping item_id -> graded score, or set/list of relevant IDs.
        k: Cutoff rank (must be >= 1).
        gain_formula: 'exp' or 'linear'.
        
    Returns:
        NDCG@K float value between 0.0 and 1.0.
    """
    if k <= 0:
        return 0.0
        
    if isinstance(relevance, (set, list)):
        relevance_scores = {item: 1.0 for item in relevance}
    elif isinstance(relevance, dict):
        relevance_scores = {k_item: float(v) for k_item, v in relevance.items() if float(v) > 0}
    else:
        return 0.0
        
    if not relevance_scores:
        return 0.0
        
    actual_dcg = calculate_dcg_at_k(retrieved_ids, relevance_scores, k, gain_formula=gain_formula)
    
    # Calculate IDCG (Ideal DCG) by sorting all relevant scores descending
    sorted_ideal_scores = sorted(relevance_scores.values(), reverse=True)[:k]
    idcg = 0.0
    for rank_idx, rel in enumerate(sorted_ideal_scores, start=1):
        discount = math.log2(rank_idx + 1)
        if gain_formula == "exp":
            gain = (2.0 ** rel) - 1.0
        else:
            gain = rel
        idcg += gain / discount
        
    if idcg <= 0.0:
        return 0.0
        
    return float(actual_dcg / idcg)


@dataclass
class QueryEvaluationResult:
    """Evaluation metrics for a single query test case."""
    query_id: str
    query: str
    retrieved_count: int
    relevant_count: int
    recall: Dict[int, float] = field(default_factory=dict)
    precision: Dict[int, float] = field(default_factory=dict)
    hit_rate: Dict[int, float] = field(default_factory=dict)
    ndcg: Dict[int, float] = field(default_factory=dict)
    mrr_at_k: Dict[int, float] = field(default_factory=dict)
    map_at_k: Dict[int, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    retrieved_ids: List[str] = field(default_factory=list)
    relevant_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MetricStats:
    """Statistical aggregation for a metric across queries."""
    mean: float = 0.0
    std: float = 0.0
    min: float = 0.0
    max: float = 0.0
    median: float = 0.0


@dataclass
class EvaluationSummary:
    """Aggregated evaluation summary for a retrieval strategy across all benchmark queries."""
    strategy_name: str
    total_queries: int
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    recall: Dict[int, float] = field(default_factory=dict)
    precision: Dict[int, float] = field(default_factory=dict)
    hit_rate: Dict[int, float] = field(default_factory=dict)
    ndcg: Dict[int, float] = field(default_factory=dict)
    mrr: Dict[int, float] = field(default_factory=dict)
    map_score: Dict[int, float] = field(default_factory=dict)
    query_results: List[QueryEvaluationResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["query_results"] = [q.to_dict() for q in self.query_results]
        return d


def evaluate_query(
    query_id: str,
    query: str,
    retrieved_ids: List[str],
    relevance: Union[Set[str], List[str], Dict[str, float]],
    k_list: List[int] = [1, 3, 5, 10],
    latency_ms: float = 0.0
) -> QueryEvaluationResult:
    """Computes all IR evaluation metrics for a single query across multiple cutoff thresholds k."""
    if isinstance(relevance, (set, list)):
        relevant_ids = list(relevance)
        relevance_dict = {item: 1.0 for item in relevant_ids}
    else:
        relevance_dict = {k_item: float(v) for k_item, v in relevance.items() if float(v) > 0}
        relevant_ids = list(relevance_dict.keys())
        
    result = QueryEvaluationResult(
        query_id=query_id,
        query=query,
        retrieved_count=len(retrieved_ids),
        relevant_count=len(relevant_ids),
        latency_ms=latency_ms,
        retrieved_ids=retrieved_ids,
        relevant_ids=relevant_ids
    )
    
    for k in k_list:
        result.recall[k] = round(calculate_recall_at_k(retrieved_ids, relevant_ids, k), 4)
        result.precision[k] = round(calculate_precision_at_k(retrieved_ids, relevant_ids, k), 4)
        result.hit_rate[k] = round(calculate_hit_rate_at_k(retrieved_ids, relevant_ids, k), 4)
        result.ndcg[k] = round(calculate_ndcg_at_k(retrieved_ids, relevance_dict, k), 4)
        result.mrr_at_k[k] = round(calculate_mrr_at_k(retrieved_ids, relevant_ids, k), 4)
        result.map_at_k[k] = round(calculate_map_at_k(retrieved_ids, relevant_ids, k), 4)
        
    return result


def aggregate_query_evaluations(
    strategy_name: str,
    query_results: List[QueryEvaluationResult],
    k_list: List[int] = [1, 3, 5, 10]
) -> EvaluationSummary:
    """Aggregates a list of single QueryEvaluationResult objects into an EvaluationSummary."""
    total_q = len(query_results)
    if total_q == 0:
        return EvaluationSummary(strategy_name=strategy_name, total_queries=0)
        
    latencies = [q.latency_ms for q in query_results]
    sorted_latencies = sorted(latencies)
    
    def _percentile(data: List[float], p: float) -> float:
        if not data:
            return 0.0
        k_idx = (len(data) - 1) * p
        f = math.floor(k_idx)
        c = math.ceil(k_idx)
        if f == c:
            return data[int(k_idx)]
        d0 = data[int(f)] * (c - k_idx)
        d1 = data[int(c)] * (k_idx - f)
        return d0 + d1

    avg_latency = float(sum(latencies) / total_q)
    p50_latency = _percentile(sorted_latencies, 0.50)
    p95_latency = _percentile(sorted_latencies, 0.95)
    p99_latency = _percentile(sorted_latencies, 0.99)
    
    summary = EvaluationSummary(
        strategy_name=strategy_name,
        total_queries=total_q,
        avg_latency_ms=round(avg_latency, 2),
        p50_latency_ms=round(p50_latency, 2),
        p95_latency_ms=round(p95_latency, 2),
        p99_latency_ms=round(p99_latency, 2),
        query_results=query_results
    )
    
    for k in k_list:
        recalls = [q.recall.get(k, 0.0) for q in query_results]
        precisions = [q.precision.get(k, 0.0) for q in query_results]
        hits = [q.hit_rate.get(k, 0.0) for q in query_results]
        ndcgs = [q.ndcg.get(k, 0.0) for q in query_results]
        mrrs = [q.mrr_at_k.get(k, 0.0) for q in query_results]
        maps = [q.map_at_k.get(k, 0.0) for q in query_results]
        
        summary.recall[k] = round(sum(recalls) / total_q, 4)
        summary.precision[k] = round(sum(precisions) / total_q, 4)
        summary.hit_rate[k] = round(sum(hits) / total_q, 4)
        summary.ndcg[k] = round(sum(ndcgs) / total_q, 4)
        summary.mrr[k] = round(sum(mrrs) / total_q, 4)
        summary.map_score[k] = round(sum(maps) / total_q, 4)
        
    return summary
