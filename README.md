# RAG Knowledge Assistant

A production-style Retrieval-Augmented Generation (RAG) knowledge assistant built from scratch in Python. This project implements a modular document processing, vector search, sparse keyword retrieval, hybrid fusion, and LLM-grounded QA pipeline, designed for performance evaluation and comparison of search retrieval methods.

---

## Current Progress & Architecture

The system has completed **Phase 1 (Ingestion & Text Processing)**, **Phase 2 (FAISS Indexing & basic RAG)**, **Step 7 (Structured Source Citations API)**, **Phase 8 (BM25 Sparse Keyword & Hybrid Search with RRF / Alpha Fusion)**, **Step 9 (Cross-Encoder Reranker Integration)**, **Step 10 (Evaluation Metrics & Retrieval Benchmark Suite)**, and **Phase 11 (Two-Tier Semantic Caching with Exact & Vector Similarity Matching)**:

```
                  ┌─────────────────┐
                  │   User Query    │
                  └────────┬────────┘
                           │
             ┌─────────────▼─────────────┐
             │ Tier 1: Exact Hash Cache  │ ──(Exact Hit)──► [ < 1ms Cached Answer ]
             └─────────────┬─────────────┘
                           │ (Miss)
             ┌─────────────▼─────────────┐
             │ Tier 2: FAISS Vector Cache│ ──(Semantic Hit)► [ < 10ms Cached Answer ]
             └─────────────┬─────────────┘
                           │ (Miss)
                           ↓
             ┌───────────────────────────┐
             │ Stage 1: Hybrid Retriever │ (FAISS Dense + BM25 Sparse Fusion)
             └─────────────┬─────────────┘
                           ↓ (Candidate pool)
             ┌───────────────────────────┐
             │ Stage 2: Cross-Encoder    │ (ms-marco-MiniLM-L-6-v2)
             │        Reranker           │
             └─────────────┬─────────────┘
                           ↓ (Top-k precision passages)
                  ┌─────────────────┐
                  │ Context Builder │ (Grounded prompts with citations)
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │      LLM        │ (Gemini 1.5 Flash API connector)
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │ Answer + Cache  │ (Stores response in Tier 1 & 2 caches)
                  └─────────────────┘
```

### Completed Features
* **Document Parser:** Page-aware PDF parsing (via `pypdf`), markdown, and plain text processing.
* **Flexible Chunker:** Splits text into manageable sections using words, characters, sentences, or paragraphs with user-configured sliding window overlap.
* **Dense Embedding Generation:** Locally computes 384-dimension embeddings using `all-MiniLM-L6-v2` via `sentence-transformers`.
* **FAISS Vector Search:** Indexes embeddings using Inner Product indexing (`IndexFlatIP`) with L2 normalization for Cosine Similarity.
* **BM25 Sparse Keyword Search:** Self-contained BM25Okapi inverted index engine with term frequency saturation, document length normalization, and IDF smoothing.
* **Hybrid Search (RRF & Weighted Fusion):** Combines dense vector semantic relevance with sparse keyword precision using Reciprocal Rank Fusion (RRF) or Alpha-Weighted Min-Max score fusion. Supports `hybrid`, `dense`, and `sparse` search modes.
* **Cross-Encoder Reranking (Step 9):** Employs `cross-encoder/ms-marco-MiniLM-L-6-v2` to perform full query-passage cross-attention over candidate sets, significantly improving top-rank precision for tricky and ambiguous queries.
* **Direct LLM HTTP Client:** Fast and lightweight HTTP connection to Google's Gemini API (`gemini-1.5-flash`), featuring prompt grounding rules to prevent model hallucinations.
* **Evaluation & Benchmark Suite (Step 10):** Information Retrieval evaluation framework computing **Recall@K**, **Precision@K**, **Hit Rate@K**, **MRR@K**, **NDCG@K** (binary and graded relevance), **MAP@K**, and latency profiling across all retrieval strategies with head-to-head win/loss analysis.
* **Two-Tier Semantic Caching (Phase 11):** High-speed gateway intercepting repeated and paraphrased queries:
  - **Tier 1 (Exact Hash Match):** Normalized string matching with $O(1)$ lookup latency ($<1\text{ms}$).
  - **Tier 2 (Semantic Vector Match):** FAISS Cosine Similarity search over query embeddings with configurable threshold ($\ge 0.90$) for sub-10ms paraphrase hits.
  - **Eviction & Lifecycle:** LRU capacity eviction, configurable TTL expiration, document-level cache invalidation on upload, and telemetry stats tracking.

---

## Directory Structure

```text
rag-knowledge-assistant/
├── app/
│   ├── __init__.py
│   ├── services.py          # Shared singleton handlers (model, FAISS, BM25, Reranker, Hybrid, Cache)
│   ├── main.py              # FastAPI server entry point
│   ├── api/
│   │   ├── __init__.py
│   │   ├── documents.py     # Dual document uploading and indexing router
│   │   ├── chat.py          # Hybrid RAG grounded query, cache gateway, and chat router
│   │   ├── evaluation.py    # Multi-strategy benchmark evaluation router
│   │   └── cache.py         # Semantic cache management and stats router
│   ├── cache/
│   │   ├── __init__.py
│   │   └── semantic_cache.py # Two-tier exact & vector semantic cache engine
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── parser.py        # Extracts text page-by-page from uploads
│   │   ├── chunker.py       # Configurable sliding-window document splitter
│   │   └── embeddings.py    # Local Sentence Transformer embeddings manager
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── vector_search.py # FAISS vector indexer and search manager
│   │   ├── bm25_search.py   # BM25Okapi sparse keyword indexer
│   │   ├── reranker.py      # Cross-Encoder passage reranker (ms-marco-MiniLM-L-6-v2)
│   │   └── hybrid_search.py # Two-stage Hybrid search manager (RRF / Weighted + Reranking)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py       # IR metrics (Recall@K, MRR@K, NDCG@K, Precision@K, MAP@K)
│   │   ├── dataset.py       # EvaluationQuery and EvaluationDataset container
│   │   └── evaluator.py     # Multi-strategy benchmark runner and comparison tables
│   └── generation/
│       ├── __init__.py
│       ├── prompts.py       # RAG context formatting templates
│       └── llm.py           # Gemini HTTP connector client
├── data/                    # Storage folder for uploaded files, indexes, and cache
├── scratch/
│   ├── test_ingestion.py    # Verify parsing, chunking, and local embeddings
│   ├── test_rag.py          # Verify FAISS indexing and prompt retrieval end-to-end
│   ├── test_hybrid.py       # Compare Dense, Sparse (BM25), and Hybrid (RRF) search
│   ├── test_reranker.py     # Verify Two-Stage Hybrid + Cross-Encoder reranking
│   ├── run_evaluation_benchmark.py # Multi-strategy benchmark evaluation runner
│   └── test_semantic_caching.py # Live demonstration of exact & semantic cache speedups
├── tests/
│   ├── __init__.py
│   ├── test_parser.py
│   ├── test_chunker.py
│   ├── test_vector_search.py
│   ├── test_bm25.py
│   ├── test_hybrid_search.py
│   ├── test_reranker.py
│   ├── test_evaluation.py   # IR metrics & evaluator tests
│   ├── test_cache.py        # Semantic cache unit & API tests
│   └── test_api.py          # Integration tests for endpoints
├── .env.example             # Template for API keys
├── .env                     # Local environment file (API keys config)
├── .gitignore               # Configured file excludes
├── pytest.ini               # Pytest configurations
├── requirements.txt         # Project dependencies
└── README.md                # Documentation
```

---

## Getting Started

### 1. Installation & Virtual Environment Setup
Make sure you have Python 3.14+ installed. Run the following commands to create a virtual environment and install packages using `uv` (or standard `pip`):

```powershell
# Create the virtual environment
uv venv .venv

# Install dependencies
uv pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your Google Gemini API key:

```env
PORT=8000
HOST=0.0.0.0
GEMINI_API_KEY=your-gemini-api-key-here
```

### 3. Start the Backend API Server
Start the FastAPI server locally:

```powershell
# Using the main runner
.venv\Scripts\python app/main.py

# Or directly through uvicorn
.venv\Scripts\python -m uvicorn app.main:app --reload
```

The interactive Swagger API documentation will be available at `http://localhost:8000/docs`.

---

## Running Verification & Tests

### Run Automated Unit Tests
Our unit test suite covers parsing logic, chunk boundaries, FAISS dense indexing, BM25 sparse indexing, RRF / Weighted Hybrid fusion, Cross-Encoder reranking, IR metrics, Semantic Caching, and REST APIs:

```powershell
.venv\Scripts\python -m pytest
```

### Run Pipeline Integration Scripts

1. **Verify Ingestion Pipeline:** Runs a text extraction, chunking, and local embedding check:
   ```powershell
   .venv\Scripts\python scratch/test_ingestion.py
   ```

2. **Verify Hybrid Search Pipeline:** Demonstrates Dense vs Sparse vs Hybrid (RRF) retrieval side-by-side:
   ```powershell
   .venv\Scripts\python scratch/test_hybrid.py
   ```

3. **Verify Cross-Encoder Reranker Pipeline:** Demonstrates Two-Stage Dense/Sparse/Hybrid candidate retrieval + Cross-Encoder reranking:
   ```powershell
   .venv\Scripts\python scratch/test_reranker.py
   ```

4. **Run Retrieval Benchmark Evaluation:** Compares all 7 retrieval strategies across Recall@K, MRR@K, NDCG@K, Precision@K, MAP@K, and Latency:
   ```powershell
   .venv\Scripts\python scratch/run_evaluation_benchmark.py
   ```

5. **Verify Semantic Caching:** Demonstrates Cold Run vs Tier 1 Exact Match vs Tier 2 Semantic Paraphrase Cache speedups:
   ```powershell
   .venv\Scripts\python scratch/test_semantic_caching.py
   ```

6. **Verify End-to-End RAG:** Ingests document data, retrieves query context blocks, and queries the LLM:
   ```powershell
   .venv\Scripts\python scratch/test_rag.py
   ```

---

## Upcoming Phases
* **Step 12:** React frontend implementation.
* **Step 13:** Dockerization.
* **Step 14:** In-depth benchmarking and latency evaluation.


