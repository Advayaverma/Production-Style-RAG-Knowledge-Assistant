import sys
import os
from pathlib import Path
from dotenv import load_dotenv

# Add project root to python path
sys.path.append(str(Path(__file__).parent.parent))

# Load environment variables from .env
load_dotenv()

from app.ingestion.parser import DocumentParser
from app.ingestion.chunker import DocumentChunker
from app.ingestion.embeddings import EmbeddingGenerator
from app.retrieval.vector_search import FAISSIndex
from app.retrieval.bm25_search import BM25Index
from app.retrieval.hybrid_search import HybridRetriever
from app.generation.llm import LLMGenerator
from app.generation.prompts import RAG_SYSTEM_PROMPT, RAG_USER_TEMPLATE

def main():
    print("=== Hybrid RAG Retrieval (FAISS + BM25 + RRF) Demonstration Pipeline ===")
    
    # 1. Sample document containing both technical identifiers and conceptual explanations
    doc_content = """
    Project Antigravity (PA-2026) is a specialized AI development project launched by the DeepMind team. 
    The core coordinator engine is named Antigravity-Core v2.4, which uses a combination of planning modes and execution loops.
    
    For storage, Antigravity uses IndexFlatIP in FAISS for dense vector search and BM25Okapi for exact keyword indexing.
    The sparse retriever processes alphanumeric tokens like PA-2026 and Antigravity-Core, ensuring no critical identifiers are missed.
    
    When a developer issues a prompt, the HybridRetriever invokes Reciprocal Rank Fusion (RRF with k=60).
    RRF combines rank lists from dense and sparse retrievers without requiring manual score calibration.
    
    Semantic caching reduces system latency by up to 80% and prevents redundant API queries to Gemini 1.5 Flash.
    """
    
    temp_file = Path("hybrid_demo_doc.txt")
    temp_file.write_text(doc_content, encoding="utf-8")
    print(f"Created temporary demo file: {temp_file.name}")
    
    try:
        # 2. Ingest and Chunk
        print("\n[Step 1] Ingesting and chunking document...")
        pages = DocumentParser.parse_file(temp_file)
        chunks = DocumentChunker.chunk_pages(pages, strategy="sentence", chunk_size=2, overlap=1)
        print(f"Generated {len(chunks)} chunks.")
        
        # 3. Dense Indexing (FAISS)
        print("\n[Step 2] Generating MiniLM embeddings and populating FAISS Index...")
        embed_gen = EmbeddingGenerator()
        texts = [c["text"] for c in chunks]
        embeddings = embed_gen.generate(texts)
        
        faiss_index = FAISSIndex(dimension=embed_gen.embedding_dim)
        faiss_index.add_chunks(chunks, embeddings)
        print(f"FAISS dense index populated with {faiss_index.index.ntotal} vectors.")
        
        # 4. Sparse Indexing (BM25)
        print("\n[Step 3] Tokenizing and populating BM25 Sparse Index...")
        bm25_index = BM25Index()
        bm25_index.add_chunks(chunks)
        print(f"BM25 sparse index populated with {bm25_index.corpus_size} chunks.")
        
        # 5. Hybrid Retriever Setup
        retriever = HybridRetriever(
            faiss_index=faiss_index,
            bm25_index=bm25_index,
            embedding_generator=embed_gen
        )
        
        # Test Query with exact identifier "PA-2026"
        query = "What is the coordinator engine and version in PA-2026?"
        print(f"\n[Step 4] Executing Comparative Retrieval for query: '{query}'")
        
        # 5a. Dense Only
        dense_results = retriever.search(query, top_k=2, mode="dense")
        print("\n--- Dense (FAISS) Top-2 ---")
        for rank, (c, score) in enumerate(dense_results, 1):
            print(f"  {rank}. [Score: {score:.4f}] {c['text'][:90]}...")
            
        # 5b. Sparse Only (BM25)
        sparse_results = retriever.search(query, top_k=2, mode="sparse")
        print("\n--- Sparse (BM25) Top-2 ---")
        for rank, (c, score) in enumerate(sparse_results, 1):
            print(f"  {rank}. [Score: {score:.4f}] {c['text'][:90]}...")
            
        # 5c. Hybrid (RRF)
        hybrid_results = retriever.search(query, top_k=2, mode="hybrid", fusion_strategy="rrf")
        print("\n--- Hybrid (RRF) Top-2 ---")
        context_parts = []
        for rank, (c, score) in enumerate(hybrid_results, 1):
            print(f"  {rank}. [RRF Score: {score:.5f}] {c['text'][:90]}...")
            citation = f"[Source: {c['document']}, Page {c['page']}]"
            context_parts.append(f"{citation}\n{c['text']}")
            
        # 6. Assemble Grounded Prompt & Query LLM
        context_blocks_str = "\n\n".join(context_parts)
        user_prompt = RAG_USER_TEMPLATE.format(
            context_blocks=context_blocks_str,
            question=query
        )
        
        print("\n[Step 5] LLM Generation with Hybrid Grounding...")
        llm = LLMGenerator()
        if not llm.api_key or llm.api_key.strip() == "":
            print("Notice: GEMINI_API_KEY is not set. Skipping LLM API network call.")
            print("Hybrid search pipeline completed and validated successfully!")
        else:
            print("Querying Gemini 1.5 Flash API...")
            answer = llm.generate(prompt=user_prompt, system_instruction=RAG_SYSTEM_PROMPT)
            print("\n--- LLM ANSWER ---")
            print(answer)
            print("-------------------")
            
    finally:
        if temp_file.exists():
            temp_file.unlink()
            print("\nCleaned up temporary demo file.")

if __name__ == "__main__":
    main()
