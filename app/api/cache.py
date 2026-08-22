from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from app.services import get_semantic_cache, save_cache

router = APIRouter()

class InvalidateDocumentRequest(BaseModel):
    document_name: str = Field(..., description="The filename of the document to invalidate from cache.")


class InvalidateResponse(BaseModel):
    document_name: str
    invalidated_count: int
    message: str


@router.get("/stats")
async def get_cache_stats():
    """Returns telemetry and operational statistics for the Semantic Cache."""
    try:
        cache = get_semantic_cache()
        return cache.get_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch cache stats: {str(e)}")


@router.get("/entries")
async def list_cache_entries(
    limit: int = Query(50, ge=1, le=500, description="Maximum number of cached entries to return")
):
    """Returns recently cached queries and answers for debugging and monitoring."""
    try:
        cache = get_semantic_cache()
        entries = [e.to_dict() for e in cache.entries[:limit]]
        # Strip long embeddings for network payload efficiency
        for e in entries:
            e["embedding"] = None if e.get("embedding") is not None else None
        return {
            "total_entries": len(cache.entries),
            "returned_count": len(entries),
            "entries": entries
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list cache entries: {str(e)}")


@router.post("/clear")
async def clear_cache(
    reset_stats: bool = Query(False, description="Whether to also reset request and hit counters to zero")
):
    """Clears all entries from the Semantic Cache."""
    try:
        cache = get_semantic_cache()
        entry_count = len(cache.entries)
        cache.clear(reset_stats=reset_stats)
        save_cache()
        return {
            "status": "success",
            "message": f"Successfully cleared {entry_count} entries from Semantic Cache.",
            "reset_stats": reset_stats
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear cache: {str(e)}")


@router.post("/invalidate", response_model=InvalidateResponse)
async def invalidate_document_cache(request: InvalidateDocumentRequest):
    """Invalidates all cached queries that reference a given document."""
    try:
        cache = get_semantic_cache()
        count = cache.invalidate_document(request.document_name)
        save_cache()
        return InvalidateResponse(
            document_name=request.document_name,
            invalidated_count=count,
            message=f"Successfully invalidated {count} cache entries referencing '{request.document_name}'."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to invalidate document cache: {str(e)}")
