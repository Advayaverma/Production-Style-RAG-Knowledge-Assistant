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
from app.generation.llm import LLMGenerator
from app.generation.prompts import RAG_SYSTEM_PROMPT, RAG_USER_TEMPLATE

def main():
    print("=== RAG Retrieval and Generation Test Pipeline ===")
    
    # 1. Sample document content about a fictional topic (Project Antigravity)
    doc_content = """
    Project Antigravity (PA-2026) is a specialized AI development project launched by the DeepMind team. 
    The core objective is to create agentic coding systems that pair-program with human developers.
    The main coordinator engine is named Antigravity-Core, which uses a combination of planning modes and execution loops.
    
    Unlike standard models, Project Antigravity operates on Windows using powershell commands and is configured
    via standard JSON specifications called customizations. Customizations consist of Skills and Rules.
    Skills are directory structures containing a SKILL.md file with instructions and YAML frontmatter.
    Rules are written directly in markdown format and appended to AGENTS.md in the customization roots.
    
    The project uses semantic cache systems. When a user asks a question, the system first encodes it
    and checks a local cache to identify if a similar query was answered recently. This cache reduces latency
    by up to 80% and prevents redundant API calls.
    """
    
    temp_file = Path("antigravity_doc.txt")
    temp_file.write_text(doc_content, encoding="utf-8")
    print(f"Created temp file: {temp_file.name}")
    
    try:
        # 2. Parse and chunk
        print("\n[Step 1] Ingesting document...")
        pages = DocumentParser.parse_file(temp_file)
        # Using smaller chunk sizes to simulate multiple chunks
        chunks = DocumentChunker.chunk_pages(pages, strategy="word", chunk_size=35, overlap=10)
        print(f"Generated {len(chunks)} chunks.")
        
        # 3. Generate embeddings
        print("\n[Step 2] Computing chunk embeddings (MiniLM)...")
        embed_gen = EmbeddingGenerator()
        texts = [c["text"] for c in chunks]
        embeddings = embed_gen.generate(texts)
        
        # 4. Store in FAISS
        print("\n[Step 3] Populate FAISS Index...")
        index = FAISSIndex(dimension=embed_gen.embedding_dim)
        index.add_chunks(chunks, embeddings)
        print(f"FAISS index loaded with {index.index.ntotal} vectors.")
        
        # 5. Define query and search
        query = "What is the coordinator engine of Project Antigravity and what does it do?"
        print(f"\n[Step 4] Retrieving context for query: '{query}'")
        query_emb = embed_gen.generate(query)
        retrieved = index.search(query_emb, top_k=2)
        
        print(f"Retrieved {len(retrieved)} relevant chunks:")
        context_parts = []
        for i, (chunk, score) in enumerate(retrieved):
            print(f"  {i+1}. Document: {chunk['document']} (Page {chunk['page']}) | Similarity Score: {score:.4f}")
            print(f"     Snippet: {chunk['text'][:130]}...")
            
            # Format block representation
            citation = f"[Source: {chunk['document']}, Page {chunk['page']}]"
            context_parts.append(f"{citation}\n{chunk['text']}")
            
        # 6. Format prompts
        context_blocks_str = "\n\n".join(context_parts)
        user_prompt = RAG_USER_TEMPLATE.format(
            context_blocks=context_blocks_str,
            question=query
        )
        
        print("\n[Step 5] Assembling RAG Prompt...")
        print("--- SYSTEM PROMPT ---")
        print(RAG_SYSTEM_PROMPT)
        print("--- USER PROMPT ---")
        print(user_prompt)
        print("-------------------")
        
        # 7. Call LLM
        print("\n[Step 6] Running LLM generation...")
        llm = LLMGenerator()
        if not llm.api_key or llm.api_key.strip() == "":
            print("\nWARNING: GEMINI_API_KEY environment variable is empty or missing in '.env'!")
            print("Please add a valid Gemini API key to '.env' to run the LLM completion.")
            print("Retrieval pipeline tested successfully!")
        else:
            print("Sending request to Gemini API...")
            response = llm.generate(prompt=user_prompt, system_instruction=RAG_SYSTEM_PROMPT)
            print("\n--- LLM RESPONSE ---")
            print(response)
            print("--------------------")
            
    finally:
        if temp_file.exists():
            temp_file.unlink()
            print("\nCleaned up temp file.")

if __name__ == "__main__":
    main()
