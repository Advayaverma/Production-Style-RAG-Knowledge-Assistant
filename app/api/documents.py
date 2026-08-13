import shutil
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Query, HTTPException
from app.ingestion.parser import DocumentParser
from app.ingestion.chunker import DocumentChunker
from app.services import get_embedding_generator, get_faiss_index, save_faiss_index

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
    computes embeddings locally, and inserts them into the FAISS index.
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
            
        # Generate embeddings
        embed_gen = get_embedding_generator()
        texts = [chunk["text"] for chunk in chunks]
        embeddings = embed_gen.generate(texts)
        
        # Add to global FAISS index
        faiss_index = get_faiss_index()
        faiss_index.add_chunks(chunks, embeddings)
        
        # Persist index changes to disk
        save_faiss_index()
        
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
                "total_indexed_vectors": faiss_index.index.ntotal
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
