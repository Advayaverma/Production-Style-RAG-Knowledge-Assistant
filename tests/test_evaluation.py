import math
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.evaluation.metrics import (
    calculate_recall_at_k,
    calculate_precision_at_k,
    calculate_hit_rate_at_k,
    calculate_mrr_at_k,
    calculate_map_at_k,
    calculate_dcg_at_k,
    calculate_ndcg_at_k,
    evaluate_query,
    aggregate_query_evaluations
)
from app.evaluation.dataset import EvaluationQuery, EvaluationDataset
from app.evaluation.evaluator import RetrievalEvaluator
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.vector_search import FAISSIndex
from app.retrieval.bm25_search import BM25Index

client = TestClient(app)

class MockEmbeddingGenerator:
    embedding_dim = 4
    def generate(self, text):
        if isinstance(text, list):
            return np.array([[1.0, 0.0, 0.0, 0.0] for _ in text], dtype=np.float32)
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

class MockCrossEncoder:
    def predict(self, pairs):
        scores = []
        for query, text in pairs:
            if "exact" in text.lower() or "target" in text.lower():
                scores.append(5.0)
            else:
                scores.append(1.0)
        return scores


# ============================================================================
# 1. Pure Metric Function Unit Tests
# ============================================================================

def test_recall_at_k():
    retrieved = ["doc1", "doc2", "doc3", "doc4"]
    relevant = {"doc2", "doc4", "doc5"}  # 3 total relevant

    assert calculate_recall_at_k(retrieved, relevant, k=1) == 0.0  # doc1 not in relevant
    assert calculate_recall_at_k(retrieved, relevant, k=2) == pytest.approx(1 / 3)  # doc2
    assert calculate_recall_at_k(retrieved, relevant, k=4) == pytest.approx(2 / 3)  # doc2, doc4

    # Edge cases
    assert calculate_recall_at_k([], relevant, k=5) == 0.0
    assert calculate_recall_at_k(retrieved, [], k=5) == 0.0
    assert calculate_recall_at_k(retrieved, relevant, k=0) == 0.0
    assert calculate_recall_at_k(retrieved, relevant, k=-1) == 0.0


def test_precision_at_k():
    retrieved = ["doc1", "doc2", "doc3", "doc4"]
    relevant = {"doc1", "doc3"}

    assert calculate_precision_at_k(retrieved, relevant, k=1) == 1.0  # 1 hit / 1
    assert calculate_precision_at_k(retrieved, relevant, k=2) == 0.5  # 1 hit / 2
    assert calculate_precision_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)  # 2 hits / 3
    assert calculate_precision_at_k(retrieved, relevant, k=4) == 0.5  # 2 hits / 4

    # Edge cases
    assert calculate_precision_at_k(retrieved, [], k=2) == 0.0
    assert calculate_precision_at_k(retrieved, relevant, k=0) == 0.0


def test_hit_rate_at_k():
    retrieved = ["docA", "docB", "docC"]
    relevant = {"docB"}

    assert calculate_hit_rate_at_k(retrieved, relevant, k=1) == 0.0
    assert calculate_hit_rate_at_k(retrieved, relevant, k=2) == 1.0
    assert calculate_hit_rate_at_k(retrieved, relevant, k=3) == 1.0
    assert calculate_hit_rate_at_k(retrieved, {"docZ"}, k=3) == 0.0


def test_mrr_at_k():
    retrieved = ["doc1", "doc2", "doc3", "doc4"]

    assert calculate_mrr_at_k(retrieved, {"doc1"}, k=5) == 1.0  # 1/1
    assert calculate_mrr_at_k(retrieved, {"doc2"}, k=5) == 0.5  # 1/2
    assert calculate_mrr_at_k(retrieved, {"doc4"}, k=5) == 0.25  # 1/4
    # Relevant item at rank 4, but cutoff k=2
    assert calculate_mrr_at_k(retrieved, {"doc4"}, k=2) == 0.0
    # No relevant item
    assert calculate_mrr_at_k(retrieved, {"doc99"}, k=5) == 0.0


def test_map_at_k():
    # Retrieved: doc1 (hit), doc2 (miss), doc3 (hit), doc4 (miss)
    retrieved = ["doc1", "doc2", "doc3", "doc4"]
    relevant = {"doc1", "doc3", "doc5"}  # 3 relevant

    # At k=1: hits=1, prec@1=1.0, denom=min(1,3)=1 -> MAP=1.0
    assert calculate_map_at_k(retrieved, relevant, k=1) == 1.0

    # At k=3: rank1 hit (prec 1/1=1.0), rank3 hit (prec 2/3), denom=min(3,3)=3 -> (1 + 2/3)/3 = 5/9
    assert calculate_map_at_k(retrieved, relevant, k=3) == pytest.approx((1.0 + (2.0 / 3.0)) / 3.0)


def test_ndcg_at_k_binary():
    # Binary relevance: doc1 and doc2 are relevant
    retrieved_perfect = ["doc1", "doc2", "doc3", "doc4"]
    retrieved_inverted = ["doc3", "doc4", "doc1", "doc2"]
    relevant = {"doc1", "doc2"}

    # Perfect ranking should have NDCG@k == 1.0
    assert calculate_ndcg_at_k(retrieved_perfect, relevant, k=2) == pytest.approx(1.0)
    assert calculate_ndcg_at_k(retrieved_perfect, relevant, k=4) == pytest.approx(1.0)

    # Inverted ranking should be strictly less than 1.0 but > 0
    ndcg_inv = calculate_ndcg_at_k(retrieved_inverted, relevant, k=4)
    assert 0.0 < ndcg_inv < 1.0

    # Zero relevant items
    assert calculate_ndcg_at_k(retrieved_perfect, {}, k=4) == 0.0


def test_ndcg_at_k_graded():
    # Graded scores: doc1=3.0 (high), doc2=2.0 (med), doc3=1.0 (low), doc4=0.0 (irrelevant)
    grades = {"doc1": 3.0, "doc2": 2.0, "doc3": 1.0}

    # Ideal order: doc1, doc2, doc3
    assert calculate_ndcg_at_k(["doc1", "doc2", "doc3"], grades, k=3) == pytest.approx(1.0)

    # Suboptimal order: doc3 (1.0), doc2 (2.0), doc1 (3.0)
    suboptimal = calculate_ndcg_at_k(["doc3", "doc2", "doc1"], grades, k=3)
    assert 0.0 < suboptimal < 1.0


def test_evaluate_query_aggregation():
    retrieved = ["doc1", "doc2", "doc3"]
    relevant = {"doc1", "doc3"}

    q_res = evaluate_query(
        query_id="q1",
        query="test query",
        retrieved_ids=retrieved,
        relevance=relevant,
        k_list=[1, 3],
        latency_ms=12.5
    )

    assert q_res.query_id == "q1"
    assert q_res.recall[1] == 0.5  # 1 of 2
    assert q_res.recall[3] == 1.0  # 2 of 2
    assert q_res.precision[1] == 1.0
    assert q_res.mrr_at_k[1] == 1.0

    summary = aggregate_query_evaluations("test_strategy", [q_res], k_list=[1, 3])
    assert summary.total_queries == 1
    assert summary.avg_latency_ms == 12.5
    assert summary.recall[3] == 1.0


# ============================================================================
# 2. Evaluation Dataset Unit Tests
# ============================================================================

def test_evaluation_dataset_serialization(tmp_path):
    dataset = EvaluationDataset.create_sample_dataset()
    assert len(dataset) > 0

    file_path = tmp_path / "benchmark.json"
    dataset.save(file_path)
    assert file_path.exists()

    loaded = EvaluationDataset.load(file_path)
    assert len(loaded) == len(dataset)
    assert loaded.queries[0].query_id == dataset.queries[0].query_id


# ============================================================================
# 3. RetrievalEvaluator Integration Tests
# ============================================================================

def test_retrieval_evaluator_multi_strategy():
    faiss_idx = FAISSIndex(dimension=4)
    bm25_idx = BM25Index()
    embed_gen = MockEmbeddingGenerator()

    # Index sample chunks
    chunks = [
        {"document": "biology_fundamentals.txt", "page": 1, "text": "Photosynthesis converts solar energy to glucose."},
        {"document": "network_troubleshooting.txt", "page": 1, "text": "Error ERR-8092-B occurs on gateway timeouts."},
        {"document": "ir_search_algorithms.txt", "page": 1, "text": "RRF fusion ranking constant k sets score smoothing."}
    ]
    bm25_idx.add_chunks(chunks)
    vectors = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0]
    ], dtype=np.float32)
    faiss_idx.add_chunks(chunks, vectors)

    retriever = HybridRetriever(
        faiss_index=faiss_idx,
        bm25_index=bm25_idx,
        embedding_generator=embed_gen
    )

    evaluator = RetrievalEvaluator(retriever=retriever)
    
    # Custom 2-query benchmark
    dataset = EvaluationDataset(
        name="Mini Test Benchmark",
        queries=[
            EvaluationQuery(
                query_id="q1",
                query="photosynthesis energy",
                relevant_docs=["biology_fundamentals.txt"]
            ),
            EvaluationQuery(
                query_id="q2",
                query="ERR-8092-B gateway",
                relevant_docs=["network_troubleshooting.txt"]
            )
        ]
    )

    summaries = evaluator.evaluate_all(
        dataset=dataset,
        strategies=["sparse", "hybrid_rrf"],
        top_k=5,
        k_list=[1, 3, 5]
    )

    assert "sparse" in summaries
    assert "hybrid_rrf" in summaries
    assert summaries["sparse"].total_queries == 2
    assert summaries["sparse"].recall[5] >= 0.5

    # Check Markdown and ASCII table generation
    md_table = evaluator.generate_markdown_table(summaries)
    assert "| Strategy" in md_table or "| Retrieval Strategy" in md_table
    assert "sparse" in md_table

    ascii_table = evaluator.generate_ascii_table(summaries)
    assert "sparse" in ascii_table


def test_head_to_head_comparison():
    q1 = evaluate_query("q1", "q1 text", ["doc1"], {"doc1": 1.0}, k_list=[5])
    q2_a = evaluate_query("q2", "q2 text", ["doc2"], {"doc2": 1.0}, k_list=[5])
    q2_b = evaluate_query("q2", "q2 text", ["docX"], {"doc2": 1.0}, k_list=[5])

    summ_a = aggregate_query_evaluations("Strategy_A", [q1, q2_a], k_list=[5])
    summ_b = aggregate_query_evaluations("Strategy_B", [q1, q2_b], k_list=[5])

    comp = RetrievalEvaluator.compare_strategies_head_to_head(summ_a, summ_b, metric="ndcg", k=5)
    assert comp["wins_a"] == 1  # Strategy A won on q2
    assert comp["ties"] == 1    # Tied on q1
    assert comp["wins_b"] == 0


# ============================================================================
# 4. REST API Endpoint Integration Tests
# ============================================================================

def test_api_calculate_metrics():
    payload = {
        "query_id": "test_q",
        "query": "What is RAG?",
        "retrieved_ids": ["docA", "docB", "docC"],
        "relevant_ids": ["docA", "docC"],
        "k_list": [1, 3]
    }
    response = client.post("/api/evaluation/calculate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["query_id"] == "test_q"
    assert data["recall"]["1"] == 0.5
    assert data["recall"]["3"] == 1.0
    assert data["precision"]["1"] == 1.0
    assert data["mrr_at_k"]["1"] == 1.0


def test_api_benchmark_sample():
    response = client.get("/api/evaluation/benchmark-sample")
    assert response.status_code == 200
    data = response.json()
    assert "queries" in data
    assert len(data["queries"]) >= 5


def test_api_evaluation_run():
    payload = {
        "strategies": ["sparse", "hybrid_rrf"],
        "top_k": 3,
        "k_list": [1, 3]
    }
    response = client.post("/api/evaluation/run", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "summaries" in data
    assert "markdown_table" in data
    assert data["total_queries"] > 0
