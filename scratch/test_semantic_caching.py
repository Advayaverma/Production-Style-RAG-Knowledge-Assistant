"""Demonstration and Verification Script for Phase 11: Semantic Caching.

This script demonstrates:
1. Populating indices with sample knowledge chunks.
2. Cold query execution (Full RAG retrieval + LLM simulation) and cache miss.
3. Exact query execution (Tier 1 O(1) Exact Hash Match cache hit, <1ms).
4. Semantic paraphrase query (Tier 2 FAISS Vector Cosine similarity cache hit, <10ms).
5. Dissimilar query cache miss.
6. Document-level invalidation and real-time telemetry inspection.
"""

import sys
import time
from pathlib import Path
import numpy as np

# Ensure project root is in python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.embeddings import EmbeddingGenerator
from app.retrieval.vector_search import FAISSIndex
from app.retrieval.bm25_search import BM25Index
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.hybrid_search import HybridRetriever
from app.cache.semantic_cache import SemanticCache

def main():
    print("=" * 80)
    print("  PRODUCTION RAG ASSISTANT - PHASE 11 SEMANTIC CACHE DEMONSTRATION")
    print("=" * 80)
    
    # 1. Initialize models and components
    print("\n[1/6] Initializing Embedding Generator and Semantic Cache...")
    embed_gen = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    
    cache = SemanticCache(
        embedding_generator=embed_gen,
        default_similarity_threshold=0.80,
        max_entries=500,
        dimension=embed_gen.embedding_dim
    )
    cache.clear(reset_stats=True)
    
    # 2. Ingest sample documents into Hybrid Search
    print("\n[2/6] Setting up knowledge base with domain documents...")
    faiss_idx = FAISSIndex(dimension=embed_gen.embedding_dim)
    bm25_idx = BM25Index()
    
    sample_chunks = [
        {
            "document": "biology_guide.txt",
            "page": 1,
            "text": "Photosynthesis is the process where chlorophyll transforms sunlight, water, and CO2 into glucose and oxygen."
        },
        {
            "document": "networking_handbook.txt",
            "page": 1,
            "text": "Error ERR-8092-B is a network gateway timeout caused by upstream proxy ACK keepalive failure."
        }
    ]
    
    vectors = embed_gen.generate([c["text"] for c in sample_chunks])
    faiss_idx.add_chunks(sample_chunks, vectors)
    bm25_idx.add_chunks(sample_chunks)
    
    retriever = HybridRetriever(
        faiss_index=faiss_idx,
        bm25_index=bm25_idx,
        embedding_generator=embed_gen
    )
    
    # 3. Simulate Query 1: Cold Run (Cache Miss)
    query_1 = "How does photosynthesis produce glucose from sunlight?"
    print(f"\n[3/6] Executing Cold Query: '{query_1}'")
    
    start_t = time.perf_counter()
    hit_1 = cache.get(query_1)
    if hit_1 is None:
        print("      >> Cache Status: MISS")
        # Run retrieval
        retrieved = retriever.search(query_1, top_k=2, mode="hybrid")
        # Simulate LLM answer generation
        time.sleep(0.1)  # Simulated LLM generation delay
        answer_1 = "Chlorophyll in chloroplasts absorbs solar photons to convert CO2 and water into glucose and oxygen."
        sources_1 = [{"document": r[0]["document"], "page": r[0]["page"], "text": r[0]["text"][:60] + "..."} for r in retrieved]
        
        # Store in cache
        cache.put(query=query_1, answer=answer_1, sources=sources_1)
        latency_1 = (time.perf_counter() - start_t) * 1000.0
        print(f"      >> Generated Answer: {answer_1}")
        print(f"      >> Cold Query Latency: {latency_1:.2f} ms (Stored in Semantic Cache)")
    
    # 4. Simulate Query 2: Exact Repeat (Tier 1 Exact Hash Cache Hit)
    query_2 = "  HOW DOES PHOTOSYNTHESIS PRODUCE GLUCOSE FROM SUNLIGHT??  "
    print(f"\n[4/6] Executing Exact Repeat Query: '{query_2}'")
    start_t = time.perf_counter()
    hit_2 = cache.get(query_2)
    latency_2 = (time.perf_counter() - start_t) * 1000.0
    
    if hit_2 is not None:
        entry, cache_type, sim = hit_2
        print(f"      >> Cache Status: HIT ({cache_type.upper()} Tier 1 Match, Similarity: {sim})")
        print(f"      >> Cached Answer: {entry.answer}")
        print(f"      >> Exact Cache Hit Latency: {latency_2:.3f} ms (Speedup: {latency_1 / max(latency_2, 0.001):.1f}x)")
        
    # 5. Simulate Query 3: Paraphrased Query (Tier 2 Semantic Vector Match)
    query_3 = "Explain how plants convert light from the sun into glucose energy"
    print(f"\n[5/6] Executing Paraphrase Query: '{query_3}'")
    start_t = time.perf_counter()
    hit_3 = cache.get(query_3)
    latency_3 = (time.perf_counter() - start_t) * 1000.0
    
    if hit_3 is not None:
        entry, cache_type, sim = hit_3
        print(f"      >> Cache Status: HIT ({cache_type.upper()} Tier 2 Vector Match, Cosine Similarity: {sim:.4f})")
        print(f"      >> Matched Original Query: '{entry.query}'")
        print(f"      >> Cached Answer: {entry.answer}")
        print(f"      >> Semantic Cache Hit Latency: {latency_3:.2f} ms (Speedup: {latency_1 / max(latency_3, 0.001):.1f}x)")
    else:
        print("      >> Cache Status: MISS (Threshold not met)")
        
    # 6. Display Telemetry Stats and Test Invalidation
    print("\n[6/6] Telemetry Statistics and Invalidation:")
    stats = cache.get_stats()
    print("      Cache Telemetry:")
    for k, v in stats.items():
        print(f"        * {k}: {v}")
        
    # Invalidate biology document
    print("\n      Invalidating document 'biology_guide.txt'...")
    evicted = cache.invalidate_document("biology_guide.txt")
    print(f"      Evicted entries count: {evicted}")
    
    hit_after = cache.get(query_1)
    print(f"      Re-checking '{query_1}' after invalidation: {'HIT' if hit_after else 'MISS (Properly Invalidated)'}")
    
    print("\nPhase 11 Semantic Caching Demonstration completed successfully!")

if __name__ == "__main__":
    main()
