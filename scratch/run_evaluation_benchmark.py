"""Benchmark Evaluation Script for Production-Style RAG Knowledge Assistant.

This script:
1. Initializes FAISS, BM25, and Cross-Encoder Reranker.
2. Ingests a multi-topic synthetic benchmark corpus (Biology, Networking, IR Search, Vector DBs, RAG Prompting).
3. Evaluates all retrieval strategies:
   - Dense Only (FAISS MiniLM-L6-v2)
   - Sparse Only (BM25Okapi)
   - Hybrid (Reciprocal Rank Fusion)
   - Hybrid (Alpha Weighted Fusion)
   - Dense + Cross-Encoder Reranker
   - Sparse + Cross-Encoder Reranker
   - Two-Stage Hybrid + Cross-Encoder Reranker
4. Computes Recall@K, Precision@K, Hit Rate@K, MRR@K, NDCG@K, MAP@K, and Latency percentiles.
5. Displays a comparison table and Head-to-Head win/loss report.
"""

import sys
import os
from pathlib import Path
import numpy as np

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.embeddings import EmbeddingGenerator
from app.retrieval.vector_search import FAISSIndex
from app.retrieval.bm25_search import BM25Index
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.hybrid_search import HybridRetriever
from app.evaluation.dataset import EvaluationDataset
from app.evaluation.evaluator import RetrievalEvaluator

# Synthetic benchmark corpus documents
BENCHMARK_CORPUS = [
    {
        "document": "biology_fundamentals.txt",
        "page": 1,
        "text": (
            "Photosynthesis is the biological process by which green plants and certain organisms "
            "transform light energy, typically from the sun, into chemical energy in the form of glucose. "
            "Chlorophyll in the chloroplasts absorbs photon wavelengths while releasing oxygen as a byproduct."
        )
    },
    {
        "document": "biology_fundamentals.txt",
        "page": 2,
        "text": (
            "Cellular respiration is a metabolic pathway that breaks down glucose and produces ATP. "
            "The stages include glycolysis in the cytoplasm, the Krebs cycle in the mitochondrial matrix, "
            "and oxidative phosphorylation across the inner mitochondrial membrane."
        )
    },
    {
        "document": "network_troubleshooting.txt",
        "page": 1,
        "text": (
            "Gateway Error Code ERR-8092-B: Network gateway connection timeout. "
            "This error is triggered when the upstream reverse proxy fails to receive an ACK packet "
            "from the application backend within the 30-second keep-alive window. "
            "Resolution involves restarting the ingress listener and tuning TCP keepalive probes."
        )
    },
    {
        "document": "ir_search_algorithms.txt",
        "page": 1,
        "text": (
            "Reciprocal Rank Fusion (RRF) is an unsupervised ranking algorithm that combines ranked lists "
            "from multiple information retrieval systems. The formula score(d) = sum(1 / (k + r(d))) utilizes "
            "a constant smoothing factor k (commonly set to 60) to prevent top-ranked outliers from dominating."
        )
    },
    {
        "document": "faiss_architecture_guide.txt",
        "page": 1,
        "text": (
            "FAISS (Facebook AI Similarity Search) provides IndexFlatIP for exact Inner Product search. "
            "When embeddings are L2-normalized to unit length prior to insertion and querying, "
            "the inner product is mathematically equivalent to Cosine Similarity. "
            "For dense 384-dimensional MiniLM embeddings, IndexFlatIP provides exact nearest neighbor recall."
        )
    },
    {
        "document": "reranking_mechanisms.txt",
        "page": 1,
        "text": (
            "Cross-Encoder reranking processes the query and passage jointly through all transformer layers, "
            "enabling full cross-attention between every query token and every passage token. "
            "In contrast, bi-encoders encode query and passage independently into single vector embeddings. "
            "While bi-encoders are fast for first-stage candidate retrieval, cross-encoders achieve superior NDCG."
        )
    },
    {
        "document": "rag_prompt_engineering.txt",
        "page": 1,
        "text": (
            "Mitigating hallucinations in grounded Retrieval-Augmented Generation requires strict prompt constraints. "
            "System prompts should enforce citation attribution, require the LLM to refuse answering if the context "
            "lacks evidence, and explicitly forbid extrapolating ungrounded factual claims."
        )
    },
    {
        "document": "database_replication_models.txt",
        "page": 1,
        "text": (
            "PostgreSQL uses Write-Ahead Logging (WAL) streaming for physical replication to standby replicas. "
            "MongoDB utilizes an oplog (operations log) capped collection within replica sets for asynchronous "
            "document-level change replication and automatic failover via Raft-like election protocols."
        )
    }
]

def main():
    print("=" * 80)
    print("  PRODUCTION RAG ASSISTANT - STEP 10 BENCHMARK EVALUATION SUITE")
    print("=" * 80)
    
    # 1. Initialize models and indexes
    print("\n[1/5] Initializing Embedding Generator and Cross-Encoder Reranker...")
    embed_gen = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    
    faiss_idx = FAISSIndex(dimension=embed_gen.embedding_dim)
    bm25_idx = BM25Index()
    
    # 2. Index benchmark corpus
    print(f"\n[2/5] Indexing {len(BENCHMARK_CORPUS)} benchmark documents into FAISS and BM25...")
    texts = [c["text"] for c in BENCHMARK_CORPUS]
    embeddings = embed_gen.generate(texts)
    
    faiss_idx.add_chunks(BENCHMARK_CORPUS, embeddings)
    bm25_idx.add_chunks(BENCHMARK_CORPUS)
    print(f"      Indexed: FAISS total = {faiss_idx.index.ntotal}, BM25 corpus = {bm25_idx.corpus_size}")
    
    # 3. Create Hybrid Retriever & Evaluator
    retriever = HybridRetriever(
        faiss_index=faiss_idx,
        bm25_index=bm25_idx,
        embedding_generator=embed_gen,
        reranker=reranker
    )
    evaluator = RetrievalEvaluator(retriever=retriever)
    
    # 4. Load benchmark dataset
    dataset = EvaluationDataset.create_sample_dataset()
    print(f"\n[3/5] Loaded benchmark dataset '{dataset.name}' ({len(dataset)} queries across diverse categories).")
    
    strategies_to_test = [
        "dense",
        "sparse",
        "hybrid_rrf",
        "hybrid_weighted",
        "dense_reranked",
        "sparse_reranked",
        "hybrid_reranked"
    ]
    
    # 5. Run Evaluation
    print(f"\n[4/5] Running evaluation across {len(strategies_to_test)} retrieval strategies...")
    summaries = evaluator.evaluate_all(
        dataset=dataset,
        strategies=strategies_to_test,
        top_k=5,
        k_list=[1, 3, 5],
        match_key="document"
    )
    
    # 6. Display Markdown and ASCII Reports
    print("\n" + "=" * 80)
    print("  EVALUATION BENCHMARK RESULTS SUMMARY")
    print("=" * 80 + "\n")
    
    ascii_table = evaluator.generate_ascii_table(summaries, k_primary=3, k_max=5)
    print(ascii_table)
    
    print("\n--- Markdown Comparison Table ---")
    md_table = evaluator.generate_markdown_table(summaries, k_primary=3, k_max=5)
    print(md_table)
    
    # 7. Head-to-Head Comparison: Two-Stage Hybrid+Reranker vs Dense
    print("\n" + "=" * 80)
    print("  HEAD-TO-HEAD COMPARISON: Hybrid Reranked vs Dense Only (NDCG@5)")
    print("=" * 80)
    
    h2h = evaluator.compare_strategies_head_to_head(
        summary_a=summaries["hybrid_reranked"],
        summary_b=summaries["dense"],
        metric="ndcg",
        k=5
    )
    print(f"Strategy A (Hybrid Reranked) Wins: {h2h['wins_a']}")
    print(f"Strategy B (Dense Only) Wins:       {h2h['wins_b']}")
    print(f"Ties:                              {h2h['ties']}")
    
    print("\nQuery Breakdown:")
    for q in h2h["queries"]:
        print(f"  * [{q['query_id']}] Winner: {q['winner']:<18} | Delta: {q['delta']:+.4f} | '{q['query'][:45]}...'")

    print("\nStep 10 Evaluation Suite executed successfully!")

if __name__ == "__main__":
    main()
