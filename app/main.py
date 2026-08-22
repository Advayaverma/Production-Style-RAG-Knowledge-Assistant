from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.documents import router as documents_router
from app.api.chat import router as chat_router
from app.api.evaluation import router as evaluation_router
from app.api.cache import router as cache_router
from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()

app = FastAPI(
    title="RAG Knowledge Assistant API",
    description="A production-style RAG Knowledge Assistant API built from scratch with structured citations, hybrid search, reranking, evaluation benchmarking, and semantic caching.",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(documents_router, prefix="/api/documents", tags=["Documents Ingestion"])
app.include_router(chat_router, prefix="/api/chat", tags=["Query & Chat"])
app.include_router(evaluation_router, prefix="/api/evaluation", tags=["Evaluation & Benchmarking"])
app.include_router(cache_router, prefix="/api/cache", tags=["Semantic Caching"])

@app.get("/")
async def root():
    """Root endpoint to check API health status."""
    return {
        "status": "healthy",
        "service": "RAG Knowledge Assistant API",
        "version": "1.0.0"
    }

if __name__ == "__main__":
    import uvicorn
    import os
    
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    
    print(f"Starting server on {host}:{port}...")
    uvicorn.run("app.main:app", host=host, port=port, reload=True)
