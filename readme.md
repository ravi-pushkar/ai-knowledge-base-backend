# AI-Powered Knowledge Base Search & Enrichment

## Overview

This project is a backend API prototype for scalable, semantic knowledge base search and enrichment over large document sets.

Key features include:

- Incremental ingestion of raw text documents with chunking support.
- Vector storage using FAISS with persistent disk-backed index and metadata.
- Fast semantic search leveraging state-of-the-art Sentence Transformers embeddings.
- REST API endpoints for document ingestion, semantic search, Q&A, and completeness checks.
- Designed to efficiently handle thousands of documents and large individual files.

## Quick Start

1. Install dependencies:

`pip install -r requirements.txt`

2. Run the server locally:

`uvicorn main:app --reload`

3. Sample usage (replace queries and doc_text as needed):

- Ingest a document:

  ```
  curl -X POST "http://127.0.0.1:8000/ingest" \
    -H "Content-Type: application/json" \
    -d '{"doc_text": "Deep learning enables machines to learn complex tasks from data.", "doc_id": "doc1"}'
  ```
- Semantic search:

  ```
  curl -X POST "http://127.0.0.1:8000/search" \
    -H "Content-Type: application/json" \
    -d '{"query": "What enables machines to learn complex tasks?"}'
  ```
- Question answering:

  ```
  curl -X POST "http://127.0.0.1:8000/qa" \
    -H "Content-Type: application/json" \
    -d '{"query": "Explain deep learning."}'
  ```
- Completeness check:

  ```
  curl -X POST "http://127.0.0.1:8000/completeness" \
    -H "Content-Type: application/json" \
    -d '{"doc_id": "doc1"}'
  ```

## Design Decisions

- Used FAISS's flat L2 index for fast nearest neighbor search — simple but effective for prototype scale.
- Embedded documents at chunk-level (2048 chars) to support large files efficiently.
- Persisted vector index and chunk metadata to disk for incremental updates and durability.
- Shared singleton vector store instance across ingestion and search to avoid consistency issues.
- Selected `all-mpnet-base-v2` embedding model from Sentence Transformers for state-of-art results.
- Forced CPU usage to maintain compatibility across hardware.

## Trade-offs and Limitations (Due to 24-Hour Deadline)

- **Deduplication not implemented:** Repeated ingestion of the same document leads to multiple entries and duplicate search results.
- **No authentication or rate limiting:** API endpoints are unsecured for rapid demonstration.
- **Q&A functionality** is based solely on passage retrieval, not generative or synthesized answers.
- **File ingestion is limited** to raw text or local files specified by path; no multipart upload or remote URL fetching.
- **Minimal error handling** for malformed requests or invalid inputs.
- **Single-machine index:** No distributed or sharded FAISS support.
- **Logging is minimal and used mainly for debugging.**

## How to Extend

- Add deduplication on ingestion to avoid duplicate chunks.
- Integrate generative language models to improve Q&A quality.
- Add authentication, API keys, or OAuth.
- Support file uploads and URL ingestion.
- Improve error handling with detailed client feedback.
- Scale to distributed vector indexes with Faiss GPU or cloud services.
