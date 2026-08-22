import shutil
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Query, HTTPException
from app.ingestion.parser import DocumentParser
from app.ingestion.chunker import DocumentChunker
from app.services import (
    get_embedding_generator,
    get_faiss_index,
    get_bm25_index,
    get_semantic_cache,
    save_indices,
    reset_indices
)

router = APIRouter()

# Temporary upload storage directory
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    strategy: str = Query("word", description="Chunking strategy: 'word', 'character', 'sentence', or 'paragraph'"),
    chunk_size: int = Query(300, description="Chunk size metric (word count, character length, etc.)"),
    overlap: int = Query(50, description="Overlap size metric")
):
    """Uploads and indexes a PDF, TXT, or MD document.
    
    Extracts text, splits it into chunks with metadata using the chosen strategy, 
    computes embeddings locally, and inserts chunks into both the FAISS dense index
    and BM25 sparse keyword index for Hybrid Search.
    """
    suffix = Path(file.filename).suffix.lower()
    if suffix not in [".pdf", ".txt", ".text", ".md", ".markdown"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{suffix}'. Only PDF, TXT, and MD files are supported."
        )
        
    if strategy not in ["word", "character", "sentence", "paragraph"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported chunking strategy '{strategy}'. Must be one of: word, character, sentence, paragraph."
        )

    # Save to a temporary file in the local data/uploads directory
    temp_file_path = UPLOAD_DIR / file.filename
    try:
        with temp_file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Parse the document page-by-page
        pages = DocumentParser.parse_file(temp_file_path)
        if not pages:
            raise HTTPException(
                status_code=400,
                detail="The uploaded document contains no readable text content."
            )
            
        # Chunk document content
        chunks = DocumentChunker.chunk_pages(
            pages_data=pages,
            strategy=strategy,
            chunk_size=chunk_size,
            overlap=overlap
        )
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No non-empty text chunks could be generated from the document."
            )
            
        # 1. Generate embeddings for FAISS dense vector search
        embed_gen = get_embedding_generator()
        texts = [chunk["text"] for chunk in chunks]
        embeddings = embed_gen.generate(texts)
        
        # 2. Add chunks to FAISS dense index
        faiss_index = get_faiss_index()
        faiss_index.add_chunks(chunks, embeddings)
        
        # 3. Add chunks to BM25 sparse keyword index
        bm25_index = get_bm25_index()
        bm25_index.add_chunks(chunks)
        
        # 4. Invalidate any existing cached queries referencing this document filename
        from app.services import get_semantic_cache
        cache = get_semantic_cache()
        cache.invalidate_document(file.filename)
        
        # 5. Persist index changes and cache to disk
        save_indices()
        
        return {
            "status": "success",
            "message": f"Successfully parsed, chunked, embedded, and indexed '{file.filename}'.",
            "data": {
                "filename": file.filename,
                "strategy": strategy,
                "chunk_size": chunk_size,
                "overlap": overlap,
                "pages_parsed": len(pages),
                "chunks_generated": len(chunks),
                "total_indexed_vectors": faiss_index.index.ntotal,
                "total_indexed_sparse_docs": bm25_index.corpus_size
            }
        }
        
    except Exception as e:
        # Avoid details leakage on general exceptions, but allow HTTPExceptions to bubble up
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while processing the document: {str(e)}"
        )
    finally:
        # Always clean up the temporary upload file
        if temp_file_path.exists():
            temp_file_path.unlink()


@router.get("/summary")
async def get_documents_summary():
    """Returns a summary of all indexed documents, total chunk counts, pages, and index sizes."""
    try:
        faiss_index = get_faiss_index()
        bm25_index = get_bm25_index()
        
        # Aggregate document details from FAISS metadata
        docs_map = {}
        for chunk_id, chunk in faiss_index.metadata.items():
            doc_name = chunk.get("document", "Unknown")
            page_num = chunk.get("page", 1)
            
            if doc_name not in docs_map:
                docs_map[doc_name] = {
                    "filename": doc_name,
                    "chunks_count": 0,
                    "pages": set(),
                    "sample_text": chunk.get("text", "")[:120] + "..."
                }
            docs_map[doc_name]["chunks_count"] += 1
            docs_map[doc_name]["pages"].add(page_num)
            
        documents_list = []
        for doc_name, data in docs_map.items():
            documents_list.append({
                "filename": doc_name,
                "chunks_count": data["chunks_count"],
                "pages_count": len(data["pages"]),
                "pages_list": sorted(list(data["pages"])),
                "sample_text": data["sample_text"]
            })
            
        return {
            "total_documents": len(documents_list),
            "total_vectors": faiss_index.index.ntotal,
            "total_sparse_docs": bm25_index.corpus_size,
            "documents": sorted(documents_list, key=lambda x: x["filename"])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch documents summary: {str(e)}")


@router.post("/reset")
async def reset_all_indices():
    """Resets FAISS vector index, BM25 sparse index, and Semantic Cache."""
    try:
        reset_indices()
        return {
            "status": "success",
            "message": "Successfully reset FAISS vector index, BM25 sparse index, and Semantic Cache."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reset indices: {str(e)}")


@router.delete("/{filename}")
async def delete_document(filename: str):
    """Deletes all chunks for a given document from FAISS and BM25 indices, and invalidates cache."""
    try:
        faiss_index = get_faiss_index()
        bm25_index = get_bm25_index()
        cache = get_semantic_cache()
        
        faiss_removed = faiss_index.remove_document(filename)
        bm25_removed = bm25_index.remove_document(filename)
        cache_invalidated = cache.invalidate_document(filename)
        
        save_indices()
        
        return {
            "status": "success",
            "filename": filename,
            "faiss_chunks_removed": faiss_removed,
            "bm25_chunks_removed": bm25_removed,
            "cache_entries_invalidated": cache_invalidated,
            "message": f"Successfully removed '{filename}' and invalidated associated cache entries."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")

