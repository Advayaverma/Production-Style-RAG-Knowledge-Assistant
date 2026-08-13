# RAG Knowledge Assistant

A production-style Retrieval-Augmented Generation (RAG) knowledge assistant built from scratch in Python. This project implements a modular document processing, vector search, and LLM-grounded QA pipeline, designed for performance evaluation and comparison of search retrieval methods.

---

## Current Progress & Architecture

The system has completed **Phase 1 (Ingestion & Text Processing)** and **Phase 2 (FAISS Indexing & basic RAG)**, providing a fully tested local retrieval pipeline:

```
                  ┌─────────────────┐
                  │  User Documents │ (PDF / TXT / MD)
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │ Document Parser │ (Page-by-page PDF / TXT extraction)
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │  Text Chunker   │ (Configurable word/char/sentence sliding window)
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │   Embeddings    │ (Local all-MiniLM-L6-v2 vectors)
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │  Vector Store   │ (FAISS Cosine Similarity index)
                  └────────┬────────┘
                           ↑
User Question ──→ Query Embedding
                           ↓
                  ┌─────────────────┐
                  │ Context Builder │ (Grounded prompts with sources)
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │      LLM        │ (Gemini 1.5 Flash API connector)
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │ Answer + Citations│
                  └─────────────────┘
```

### Completed Features
* **Document Parser:** Page-aware PDF parsing (via `pypdf`), markdown, and plain text processing.
* **Flexible Chunker:** Splits text into manageable sections using words, characters, sentences, or paragraphs with user-configured sliding window overlap.
* **Dense Embedding Generation:** Locally computes 384-dimension embeddings using `all-MiniLM-L6-v2` via `sentence-transformers`.
* **FAISS Vector Search:** Indexes embeddings using Inner Product indexing (`IndexFlatIP`) with L2 normalization to compute Cosine Similarity. Supports saving and loading index directories.
* **Direct LLM HTTP Client:** Fast and lightweight HTTP connection to Google's Gemini API (`gemini-1.5-flash`), featuring prompt grounding rules to prevent model hallucinations.

---

## Directory Structure

```text
rag-knowledge-assistant/
├── app/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── parser.py        # Extracts text page-by-page from uploads
│   │   ├── chunker.py       # Configurable sliding-window document splitter
│   │   └── embeddings.py    # Local Sentence Transformer embeddings manager
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── vector_search.py # FAISS vector indexer and search manager
│   └── generation/
│       ├── __init__.py
│       ├── prompts.py       # RAG context formatting templates
│       └── llm.py           # Gemini HTTP connector client
├── data/                    # Storage folder for uploaded files and indexes
├── scratch/
│   ├── test_ingestion.py    # Verify parsing, chunking, and local embeddings
│   └── test_rag.py          # Verify FAISS indexing and prompt retrieval end-to-end
├── tests/
│   ├── __init__.py
│   ├── test_parser.py
│   ├── test_chunker.py
│   └── test_vector_search.py
├── .env.example             # Template for API keys
├── .env                     # Local environment file (API keys config)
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

---

## Running Verification & Tests

### Run Automated Unit Tests
Our unit test suite covers parsing logic, chunk boundaries, metadata retention, and FAISS indexing:

```powershell
.venv\Scripts\python -m pytest
```

### Run Pipeline Integration Scripts

1. **Verify Ingestion Pipeline:** Runs a text extraction, chunking, and local embedding check:
   ```powershell
   .venv\Scripts\python scratch/test_ingestion.py
   ```

2. **Verify RAG Retrieval Pipeline:** Ingests document data, populates FAISS, retrieves query context blocks, constructs the prompt, and queries the LLM:
   ```powershell
   .venv\Scripts\python scratch/test_rag.py
   ```

---

## Upcoming Phases
* **Step 7:** Structured Source Citations API (mapping generated responses to chunk JSON blocks).
* **Step 8:** BM25 Sparse Keyword Search integration (Hybrid Search).
* **Step 9:** Cross-Encoder Reranker integration.
* **Step 10:** Evaluation metrics (Recall@K, MRR) implementation.
