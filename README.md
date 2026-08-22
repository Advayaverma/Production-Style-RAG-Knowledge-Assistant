# RAG Knowledge Assistant

A production-style Retrieval-Augmented Generation (RAG) knowledge assistant built from scratch in Python. This project implements a modular document processing, vector search, sparse keyword retrieval, hybrid fusion, and LLM-grounded QA pipeline, designed for performance evaluation and comparison of search retrieval methods.

---

## Current Progress & Architecture

The system has completed **Phase 1 (Ingestion & Text Processing)**, **Phase 2 (FAISS Indexing & basic RAG)**, **Step 7 (Structured Source Citations API)**, **Phase 8 (BM25 Sparse Keyword & Hybrid Search with RRF / Alpha Fusion)**, **Step 9 (Cross-Encoder Reranker Integration)**, **Step 10 (Evaluation Metrics & Retrieval Benchmark Suite)**, **Phase 11 (Two-Tier Semantic Caching with Exact & Vector Similarity Matching)**, **Step 12 (Modern React Frontend Web Application)**, **Step 13 (Multi-Container Dockerization)**, and **Step 14 (In-Depth Benchmarking & Latency Evaluation Suite)**:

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
* **Modern React Frontend Web Application (Step 12):** Built with Vite, React, Lucide icons, and a dark glassmorphic design system:
  - **Chat Studio:** Conversational query stream, real-time RAG parameter sidebar (Mode, Fusion, Alpha, Top-K, Reranking, Caching), expandable source citation cards, and exact/semantic hit latency badges.
  - **Document Ingestion Hub:** Drag-and-drop file upload (.pdf, .txt, .md), configurable chunking preview (word, char, sentence, paragraph), and document library management.
  - **Evaluation & Benchmark Studio:** Interactive multi-strategy IR benchmark runner with side-by-side comparison matrix, head-to-head win/loss analysis cards, and single-query metric calculator.
  - **Semantic Cache Dashboard:** Live cache telemetry widgets (hit ratio, exact/semantic hits, misses), granular document cache invalidation tool, and query entry inspector.
  - **Architecture Visualizer:** Interactive step-by-step visual diagram explaining the 2-tier cache and 2-stage hybrid retrieval pipeline.
* **Multi-Container Dockerization (Step 13):** Production Docker environment orchestrated via Docker Compose:
  - **FastAPI Backend Container:** Lightweight `python:3.11-slim` container with CPU PyTorch and FAISS, volume-persisted index storage, and integrated healthcheck.
  - **React Frontend Container:** Multi-stage `node:20-alpine` build served via `nginx:alpine` with reverse proxying, Gzip compression, and SPA routing.
* **In-Depth Benchmarking & Latency Evaluation Suite (Step 14):**
  - **Multi-Archetype Query Sets:** Profiles exact lexical queries, semantic paraphrases, polysemous/ambiguous queries, multi-aspect synthesis, and negative/out-of-domain queries.
  - **Latency Percentiles:** Computes P50, P90, P95, and P99 latency distributions across all 7 retrieval strategies.
  - **Cache Acceleration Profiling:** Validates up to **1500× speedups** for Tier 1 Exact Hash hits ($<1\text{ms}$) and sub-10ms for Tier 2 Semantic Paraphrase hits.
  - **Automated Report Generation:** Exports `BENCHMARK_REPORT.md` and structured JSON logs.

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
│   │   ├── documents.py     # Document upload, summary, delete, and indexing router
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
│   │   ├── evaluator.py     # Multi-strategy benchmark runner and comparison tables
│   │   └── benchmark_suite.py # In-depth percentile latency & archetype benchmark suite
│   └── generation/
│       ├── __init__.py
│       ├── prompts.py       # RAG context formatting templates
│       └── llm.py           # Gemini HTTP connector client
├── frontend/                # Step 12: Modern React + Vite Frontend
│   ├── src/
│   │   ├── api/             # Frontend API client
│   │   ├── components/
│   │   │   ├── layout/      # Navbar & status indicators
│   │   │   ├── chat/        # Interactive RAG Chat & Parameters Drawer
│   │   │   ├── documents/   # File Ingestion & Document Library Hub
│   │   │   ├── evaluation/  # Multi-strategy Benchmark & Metric Calculator
│   │   │   ├── cache/       # Semantic Cache Dashboard & Invalidation
│   │   │   └── architecture/# Interactive Pipeline Visualizer
│   │   ├── styles/          # Dark glassmorphic design system
│   │   ├── App.jsx          # Root application component
│   │   └── main.jsx         # Vite entry point
│   ├── nginx.conf           # Nginx reverse proxy configuration
│   ├── Dockerfile           # Frontend multi-stage Docker build
│   ├── package.json
│   └── vite.config.js
├── data/                    # Storage folder for uploaded files, indexes, and cache
├── scratch/
│   ├── test_ingestion.py    # Verify parsing, chunking, and local embeddings
│   ├── test_rag.py          # Verify FAISS indexing and prompt retrieval end-to-end
│   ├── test_hybrid.py       # Compare Dense, Sparse (BM25), and Hybrid (RRF) search
│   ├── test_reranker.py     # Verify Two-Stage Hybrid + Cross-Encoder reranking
│   ├── run_evaluation_benchmark.py # Multi-strategy benchmark evaluation runner
│   ├── run_comprehensive_benchmark.py # In-depth benchmark runner with latency percentiles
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
├── Dockerfile               # Backend FastAPI Dockerfile
├── docker-compose.yml       # Multi-container Compose configuration
├── BENCHMARK_REPORT.md      # Generated in-depth IR & latency benchmark report
├── .env.example             # Template for API keys
├── .env                     # Local environment file (API keys config)
├── .gitignore               # Configured file excludes
├── pytest.ini               # Pytest configurations
├── requirements.txt         # Project dependencies
└── README.md                # Documentation
```

---

## Getting Started

### Option A: Running with Docker Compose (Recommended)
Make sure you have Docker Desktop installed.

```powershell
# 1. Ensure .env has your GEMINI_API_KEY
copy .env.example .env

# 2. Build and start all containers
docker compose up --build
```
- **React Frontend:** `http://localhost:3000`
- **FastAPI Backend Swagger Docs:** `http://localhost:8000/docs`

---

### Option B: Running Locally

#### 1. Installation & Virtual Environment Setup
Make sure you have Python 3.14+ and Node.js v18+ installed.

##### Backend Setup:
```powershell
uv venv .venv
uv pip install -r requirements.txt
```

##### Frontend Setup:
```powershell
cd frontend
npm install
```

#### 2. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your Google Gemini API key:
```env
PORT=8000
HOST=0.0.0.0
GEMINI_API_KEY=your-gemini-api-key-here
```

#### 3. Start the Backend API Server
```powershell
.venv\Scripts\python -m uvicorn app.main:app --reload
```
Swagger UI: `http://localhost:8000/docs`

#### 4. Start the React Frontend
In a new terminal window:
```powershell
cd frontend
npm run dev
```
Frontend UI: `http://localhost:5173`

---

## Running Verification & Benchmarks

### 1. Run Automated Unit Tests
```powershell
.venv\Scripts\python -m pytest
```

### 2. Run In-Depth Benchmarking & Latency Evaluation Suite
```powershell
.venv\Scripts\python scratch/run_comprehensive_benchmark.py
```
This evaluates all 7 retrieval strategies, profiles P50/P90/P95/P99 latency percentiles, calculates cache speedup multipliers, and exports `BENCHMARK_REPORT.md`.

### 3. Build Frontend Production Bundle
```powershell
cd frontend
npm run build
```




