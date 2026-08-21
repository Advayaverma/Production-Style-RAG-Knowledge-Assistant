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
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.hybrid_search import HybridRetriever
from app.generation.llm import LLMGenerator
from app.generation.prompts import RAG_SYSTEM_PROMPT, RAG_USER_TEMPLATE

def main():
    print("=== Two-Stage RAG Pipeline: Hybrid Search + Cross-Encoder Reranking Demonstration ===")
    
    # 1. Sample document with technical facts and subtle distractors
    doc_content = """
    Project Titan is an advanced autonomous research initiative focusing on aerospace flight dynamics.
    The primary navigation autopilot is named TitanNav v4.0, which computes trajectory updates at 100Hz.
    
    Some early prototype flight units experimented with TitanNav v1.0 and TitanNav v2.0, but both suffered from severe gyro drift issues and were completely decommissioned.
    TitanNav v3.0 resolved the gyro drift but lacked orbital thruster telemetry support.
    
    For high-altitude orbital insertion, TitanNav v4.0 is paired with the StarTracker-X optical navigation sensor.
    The StarTracker-X sensor provides micro-radian attitude accuracy under extreme solar radiation.
    
    Titan's communication module is known as DeepLink-Radio, operating in the Ka-band frequency spectrum.
    """
    
    temp_file = Path("reranker_demo_doc.txt")
    temp_file.write_text(doc_content, encoding="utf-8")
    print(f"Created temporary demo document: {temp_file.name}")
    
    try:
        # 2. Ingest and Chunk
        print("\n[Step 1] Ingesting and chunking document...")
        pages = DocumentParser.parse_file(temp_file)
        chunks = DocumentChunker.chunk_pages(pages, strategy="sentence", chunk_size=2, overlap=1)
        print(f"Generated {len(chunks)} chunks.")
        
        # 3. Dense Indexing (FAISS)
        print("\n[Step 2] Generating MiniLM embeddings and populating FAISS dense index...")
        embed_gen = EmbeddingGenerator()
        texts = [c["text"] for c in chunks]
        embeddings = embed_gen.generate(texts)
        
        faiss_index = FAISSIndex(dimension=embed_gen.embedding_dim)
        faiss_index.add_chunks(chunks, embeddings)
        print(f"FAISS index loaded with {faiss_index.index.ntotal} vectors.")
        
        # 4. Sparse Indexing (BM25)
        print("\n[Step 3] Populating BM25 sparse index...")
        bm25_index = BM25Index()
        bm25_index.add_chunks(chunks)
        print(f"BM25 index loaded with {bm25_index.corpus_size} chunks.")
        
        # 5. Initialize Cross-Encoder Reranker
        print("\n[Step 4] Initializing Cross-Encoder Reranker (cross-encoder/ms-marco-MiniLM-L-6-v2)...")
        reranker = CrossEncoderReranker()
        
        # 6. Initialize Two-Stage Hybrid Retriever
        retriever = HybridRetriever(
            faiss_index=faiss_index,
            bm25_index=bm25_index,
            embedding_generator=embed_gen,
            reranker=reranker
        )
        
        # Target Query
        query = "Which autopilot version is paired with StarTracker-X for high-altitude orbital insertion?"
        print(f"\n[Step 5] Executing Multi-Stage Comparative Retrieval for query:")
        print(f"Query: \"{query}\"")
        
        # 6a. First-Stage Dense Only
        dense_results = retriever.search(query, top_k=3, mode="dense", rerank=False)
        print("\n--- 1. Dense (FAISS) Top-3 ---")
        for rank, (c, score) in enumerate(dense_results, 1):
            print(f"  {rank}. [Dense Score: {score:.4f}] {c['text'][:85]}...")
            
        # 6b. First-Stage Sparse Only (BM25)
        sparse_results = retriever.search(query, top_k=3, mode="sparse", rerank=False)
        print("\n--- 2. Sparse (BM25) Top-3 ---")
        for rank, (c, score) in enumerate(sparse_results, 1):
            print(f"  {rank}. [BM25 Score: {score:.4f}] {c['text'][:85]}...")
            
        # 6c. First-Stage Hybrid (RRF)
        hybrid_results = retriever.search(query, top_k=3, mode="hybrid", fusion_strategy="rrf", rerank=False)
        print("\n--- 3. Hybrid (RRF) Top-3 (No Rerank) ---")
        for rank, (c, score) in enumerate(hybrid_results, 1):
            print(f"  {rank}. [RRF Score: {score:.5f}] {c['text'][:85]}...")
            
        # 6d. Stage 2: Hybrid + Cross-Encoder Reranked
        reranked_results = retriever.search(
            query,
            top_k=2,
            mode="hybrid",
            fusion_strategy="rrf",
            rerank=True,
            rerank_candidates_k=5
        )
        print("\n--- 4. Two-Stage: Hybrid (RRF) + Cross-Encoder Reranker Top-2 ---")
        context_parts = []
        for rank, (c, score) in enumerate(reranked_results, 1):
            print(f"  {rank}. [Cross-Encoder Score: {score:+.4f}] {c['text'][:85]}...")
            citation = f"[Source: {c['document']}, Page {c['page']}]"
            context_parts.append(f"{citation}\n{c['text']}")
            
        # 7. Grounded LLM Response
        print("\n[Step 6] LLM Context Grounding & Generation...")
        context_blocks_str = "\n\n".join(context_parts)
        user_prompt = RAG_USER_TEMPLATE.format(
            context_blocks=context_blocks_str,
            question=query
        )
        
        llm = LLMGenerator()
        if not llm.api_key or llm.api_key.strip() == "":
            print("Notice: GEMINI_API_KEY is not set. Skipping LLM API call.")
            print("Two-stage Cross-Encoder Reranker pipeline completed and verified successfully!")
        else:
            print("Querying Gemini 1.5 Flash API with reranked context...")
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
