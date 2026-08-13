import sys
import os
from pathlib import Path

# Add project root to python path
sys.path.append(str(Path(__file__).parent.parent))

from app.ingestion.parser import DocumentParser
from app.ingestion.chunker import DocumentChunker
from app.ingestion.embeddings import EmbeddingGenerator

def main():
    print("--- Ingestion Test Pipeline ---")
    
    # 1. Create a dummy file
    dummy_text = """
    Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to the natural intelligence displayed by animals including humans.
    AI research has been defined as the field of study of intelligent agents, which refers to any system that perceives its environment and takes actions that maximize its chance of achieving its goals.
    
    The term "artificial intelligence" had previously been used to describe machines that mimic and display "human" cognitive skills that are associated with the human mind, such as "learning" and "problem-solving". This definition has since been rejected by major AI researchers who now describe AI in terms of rationality and acting rationally, which does not limit how intelligence can be spelled out.
    
    AI applications include advanced web search engines (e.g., Google Search), recommendation systems (used by YouTube, Amazon, and Netflix), understanding human speech (such as Siri and Alexa), self-driving cars (e.g., Waymo), generative or creative tools (ChatGPT and AI art), and competing at the highest level in strategic games (such as chess and Go).
    """
    
    temp_file = Path("dummy_wiki.txt")
    temp_file.write_text(dummy_text, encoding="utf-8")
    print(f"Created temp file: {temp_file.name}")
    
    try:
        # 2. Parse file
        print("\n[Step 2] Parsing file...")
        pages_data = DocumentParser.parse_file(temp_file)
        print(f"Parsed {len(pages_data)} pages.")
        for page in pages_data:
            print(f"Page {page['page']} (length: {len(page['text'])} chars)")
            
        # 3. Chunk page data
        print("\n[Step 3] Chunking page data (strategy: word, size: 40, overlap: 10)...")
        chunks = DocumentChunker.chunk_pages(pages_data, strategy="word", chunk_size=40, overlap=10)
        print(f"Generated {len(chunks)} chunks:")
        for chunk in chunks:
            print(f"  Chunk ID: {chunk['chunk_id']} (Page: {chunk['page']}, Words: {len(chunk['text'].split())})")
            print(f"    Text: {chunk['text'][:100]}...")
            
        # 4. Generate embeddings
        print("\n[Step 4] Initializing EmbeddingGenerator...")
        embed_gen = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
        print(f"Embedding dimension: {embed_gen.embedding_dim}")
        
        print("Generating embeddings for all chunks...")
        chunk_texts = [c["text"] for c in chunks]
        embeddings = embed_gen.generate(chunk_texts)
        print(f"Generated embeddings matrix with shape: {embeddings.shape}")
        print("Ingestion verification test complete and successful!")
        
    finally:
        # Clean up
        if temp_file.exists():
            temp_file.unlink()
            print("\nCleaned up temp file.")

if __name__ == "__main__":
    main()
