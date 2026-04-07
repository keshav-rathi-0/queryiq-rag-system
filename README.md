# Advanced RAG — Document Q&A System

A production-quality Retrieval-Augmented Generation application built with Python and Streamlit.

## Features

- **Multi-query Retrieval**: Automatically generates query variants and fuses results using Reciprocal Rank Fusion (RRF)
- **LLM Cross-Encoder Reranking**: Scores each retrieved chunk with an LLM relevance judge before generating an answer
- **Hybrid Search**: Combines dense vector similarity with BM25-inspired keyword scoring
- **Semantic Chunking**: Respects paragraph and sentence boundaries with sliding-window overlap
- **Source Attribution**: Every answer shows source document, page number, relevance score, and snippet
- **Document Summarization**: Generate structured summaries per document
- **Chat History**: Multi-turn conversations with context window management
- **Document Management**: Load/remove documents at runtime with per-document filtering

## Architecture

```
app.py              — Streamlit UI (chat, sidebar, document management)
rag_pipeline.py     — Orchestrator (ingestion, query, summarization, state)
retriever.py        — Advanced retrieval (multi-query, RRF, hybrid, reranking)
embedding.py        — OpenAI embeddings + FAISS vector store
document_loader.py  — PDF/text extraction + semantic chunking
```

## Retrieval Pipeline

```
User Query
    │
    ▼
Multi-Query Expansion (LLM generates N variants)
    │
    ▼
Dense Vector Search per variant (FAISS IndexFlatIP)
    │
    ▼
Reciprocal Rank Fusion (merge & deduplicate)
    │
    ▼
Hybrid Scoring (BM25 keyword score blended in)
    │
    ▼
LLM Cross-Encoder Reranking (relevance judge)
    │
    ▼
Top-K Context → LLM Generation → Answer + Sources
```

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then:
1. Enter your OpenAI API key in the sidebar
2. Click **Initialize System**
3. Upload PDF or text files
4. Ask questions!

## Configuration

| Setting | Default | Description |
|---|---|---|
| LLM Model | gpt-4o-mini | Used for generation, reranking, query expansion |
| Embedding Model | text-embedding-3-small | 1536-dimensional embeddings |
| Chunk Size | 800 chars | Target size for semantic chunks |
| Chunk Overlap | 150 chars | Sliding window overlap |
| Retrieve Top-K | 15 | Candidates before reranking |
| Rerank Top-K | 5 | Final chunks passed to LLM |
| Query Variants | 3 | Additional query reformulations |

## Requirements

- Python 3.10+
- OpenAI API key (GPT-4o-mini or better)
- ~200MB RAM for FAISS index (scales with document count)
