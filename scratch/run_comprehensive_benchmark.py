import os
import sys
import json
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from app.services import (
    get_embedding_generator,
    get_faiss_index,
    get_bm25_index,
    get_reranker,
    get_semantic_cache,
    get_hybrid_retriever,
    save_indices,
    reset_indices
)
from app.ingestion.chunker import DocumentChunker
from app.evaluation.benchmark_suite import (
    BenchmarkSuite,
    create_comprehensive_benchmark_dataset,
    BENCHMARK_ARCHETYPES
)

def populate_sample_knowledge_base():
    """Populates the knowledge base with diverse multi-topic documents for benchmarking."""
    documents = [
        {
            "filename": "optimization.txt",
            "text": (
                "Gradient descent is an iterative first-order optimization algorithm used to find a local minimum "
                "of a differentiable function. In deep learning and machine learning, gradient descent is used to update "
                "the model weights and parameters by calculating gradients with respect to the loss function. "
                "Common variants include Stochastic Gradient Descent (SGD), Adam, and RMSprop. Learning rate decay schedules "
                "gradually decrease step size during training steps to ensure stable parameter convergence."
            ),
            "page": 1
        },
        {
            "filename": "bm25_guide.txt",
            "text": (
                "BM25 is a ranking function used by search engines to estimate the relevance of documents to a given search query. "
                "It is based on the probabilistic relevance framework. BM25 incorporates term frequency saturation via the k1 parameter "
                "and document length normalization via the b parameter. It computes Robertson-Spärck Jones Inverse Document Frequency (IDF) "
                "to penalize common terms and avoid rewarding excessively verbose documents."
            ),
            "page": 1
        },
        {
            "filename": "faiss_docs.pdf",
            "text": (
                "FAISS (Facebook AI Similarity Search) is a library for efficient similarity search and clustering of dense vectors. "
                "Using IndexFlatIP (Inner Product) with L2 normalized vectors allows computing exact Cosine Similarity distances. "
                "Measuring angle orientation between multi-dimensional representation embeddings enables high-accuracy semantic retrieval "
                "and vocabulary mismatch resolution."
            ),
            "page": 1
        },
        {
            "filename": "reranking_paper.pdf",
            "text": (
                "Cross-Encoder models like ms-marco-MiniLM-L-6-v2 perform full token-level cross-attention over query and passage pairs. "
                "Unlike bi-encoder representations that encode queries and documents independently into vector embeddings, cross-encoders "
                "capture intricate token interactions at the cost of higher latency. Using a two-stage retrieval pipeline where bi-encoders "
                "retrieve top-20 candidates and a cross-encoder reranks them provides the best trade-off between speed and top-1 precision."
            ),
            "page": 1
        },
        {
            "filename": "caching_architecture.txt",
            "text": (
                "Two-tier semantic caching optimizes RAG system latency. Tier 1 uses exact string hashing for O(1) instantaneous lookups "
                "(<1ms latency). Tier 2 uses FAISS vector similarity search to identify semantically equivalent query paraphrases (<10ms). "
                "By avoiding expensive hybrid retrieval and LLM context generation on repeated queries, semantic caching provides up to 100x speedups."
            ),
            "page": 1
        },
        {
            "filename": "hybrid_search.txt",
            "text": (
                "Hybrid search combines dense vector semantic representations with sparse lexical inverted index keywords. "
                "Reciprocal Rank Fusion (RRF) combines ranked lists from dense FAISS search and sparse BM25 search without requiring score calibration. "
                "Alpha-weighted score fusion uses Min-Max normalized scores to balance keyword precision with conceptual semantic recall."
            ),
            "page": 1
        }
    ]

    faiss_index = get_faiss_index()
    bm25_index = get_bm25_index()
    embed_gen = get_embedding_generator()

    pages_data = [
        {"text": doc["text"], "page": doc["page"], "document": doc["filename"]}
        for doc in documents
    ]
    all_chunks = DocumentChunker.chunk_pages(
        pages_data=pages_data,
        strategy="word",
        chunk_size=40,
        overlap=10
    )

    embeddings = embed_gen.generate([c["text"] for c in all_chunks])
    faiss_index.add_chunks(all_chunks, embeddings)
    bm25_index.add_chunks(all_chunks)
    save_indices()
    print(f"✅ Ingested {len(documents)} benchmark documents ({len(all_chunks)} chunks, {faiss_index.index.ntotal} vectors).")


def main():
    print("=" * 75)
    print("🚀 Running In-Depth IR & Latency Evaluation Benchmark Suite (Step 14)")
    print("=" * 75)

    # 1. Reset and populate benchmark corpus
    reset_indices()
    populate_sample_knowledge_base()

    retriever = get_hybrid_retriever()
    cache = get_semantic_cache()
    suite = BenchmarkSuite(retriever=retriever, semantic_cache=cache)

    dataset = create_comprehensive_benchmark_dataset()
    print(f"📊 Evaluating {len(dataset)} queries across {len(BENCHMARK_ARCHETYPES)} query archetypes...")

    # 2. Execute full benchmark
    results = suite.run_full_benchmark(
        dataset=dataset,
        iterations_per_query=3,
        top_k=5,
        k_list=[1, 3, 5, 10],
        alpha=0.5,
        rerank_candidates_k=20,
        match_key="document"
    )

    # 3. Print markdown report to stdout
    print("\n" + results["markdown_report"] + "\n")

    # 4. Save results to BENCHMARK_REPORT.md
    report_file = Path("BENCHMARK_REPORT.md")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(results["markdown_report"])
    print(f"📄 Detailed benchmark report written to: {report_file.resolve()}")

    # 5. Save raw results to data/benchmark_results.json
    results_json = Path("data/benchmark_results.json")
    results_json.parent.mkdir(parents=True, exist_ok=True)
    with open(results_json, "w", encoding="utf-8") as f:
        # Exclude unformatted objects
        clean_data = {k: v for k, v in results.items() if k != "markdown_report"}
        json.dump(clean_data, f, indent=2)
    print(f"💾 Raw JSON metrics written to: {results_json.resolve()}")

    print("=" * 75)
    print("✅ In-Depth Benchmark Suite execution successfully completed!")
    print("=" * 75)


if __name__ == "__main__":
    main()
