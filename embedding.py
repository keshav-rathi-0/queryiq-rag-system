"""
embedding.py - Dual-mode embedding: OpenAI (paid) or sentence-transformers (free/local).
Auto-detects which backend to use. VectorStore is backend-agnostic.
"""

import os
import pickle
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from document_loader import DocumentChunk

# ─────────────────────────────────────────────────────────────────────────────
# Backend: OpenAI
# ─────────────────────────────────────────────────────────────────────────────

class OpenAIEmbeddingModel:
    """Wraps OpenAI Embeddings API with batching."""

    SUPPORTED_MODELS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", batch_size: int = 100):
        from openai import OpenAI
        if model not in self.SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model '{model}'.")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.dimension = self.SUPPORTED_MODELS[model]
        self.batch_size = batch_size
        self.backend = "openai"
        self.display_name = f"OpenAI / {model}"

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t.replace("\n", " ") for t in texts[i: i + self.batch_size]]
            response = self.client.embeddings.create(model=self.model, input=batch)
            all_embeddings.extend([item.embedding for item in response.data])
        arr = np.array(all_embeddings, dtype=np.float32)
        faiss.normalize_L2(arr)
        return arr

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])


# ─────────────────────────────────────────────────────────────────────────────
# Backend: sentence-transformers (free/local)
# ─────────────────────────────────────────────────────────────────────────────

class LocalEmbeddingModel:
    """sentence-transformers backend — fully local, no API key needed."""

    MODEL_NAME = "all-MiniLM-L6-v2"
    DIMENSION = 384

    def __init__(self, batch_size: int = 64):
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.MODEL_NAME)
        except Exception as e:
            raise RuntimeError(
                f"Could not load local embedding model '{self.MODEL_NAME}'. "
                "Ensure you have internet access for the first run so the model can be downloaded "
                f"from HuggingFace. Original error: {e}"
            ) from e
        self.dimension = self.DIMENSION
        self.batch_size = batch_size
        self.backend = "local"
        self.display_name = f"Local / {self.MODEL_NAME}"

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,   # cosine via inner product
            show_progress_bar=False,
        )
        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])


# ─────────────────────────────────────────────────────────────────────────────
# Public factory — auto-detect mode
# ─────────────────────────────────────────────────────────────────────────────

def create_embedding_model(
    api_key: Optional[str] = None,
    openai_model: str = "text-embedding-3-small",
) -> "OpenAIEmbeddingModel | LocalEmbeddingModel":
    """
    Returns OpenAIEmbeddingModel if api_key is provided and non-empty,
    otherwise returns LocalEmbeddingModel (sentence-transformers).
    """
    if api_key and api_key.strip().startswith("sk-"):
        return OpenAIEmbeddingModel(api_key=api_key, model=openai_model)
    return LocalEmbeddingModel()


# Alias for backward-compat — rag_pipeline.py imports EmbeddingModel
EmbeddingModel = OpenAIEmbeddingModel


# ─────────────────────────────────────────────────────────────────────────────
# VectorStore (backend-agnostic)
# ─────────────────────────────────────────────────────────────────────────────

class VectorStore:
    """FAISS vector store. Works with any embedding backend."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: List[DocumentChunk] = []
        self._id_to_chunk: Dict[int, DocumentChunk] = {}

    @property
    def total_chunks(self) -> int:
        return self.index.ntotal

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")
        if embeddings.shape[0] == 0:
            return
        start_id = len(self.chunks)
        self.index.add(embeddings)
        for i, chunk in enumerate(chunks):
            doc_id = start_id + i
            self._id_to_chunk[doc_id] = chunk
            self.chunks.append(chunk)

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[DocumentChunk, float]]:
        if self.total_chunks == 0:
            return []
        top_k = min(top_k, self.total_chunks)
        scores, indices = self.index.search(query_embedding, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx in self._id_to_chunk:
                results.append((self._id_to_chunk[idx], float(score)))
        return sorted(results, key=lambda x: x[1], reverse=True)

    def get_chunks_by_source(self, source: str) -> List[DocumentChunk]:
        return [c for c in self.chunks if c.source == source]

    def get_unique_sources(self) -> List[str]:
        return list(dict.fromkeys(c.source for c in self.chunks))

    def remove_source(self, source: str) -> int:
        remaining = [(i, c) for i, c in self._id_to_chunk.items() if c.source != source]
        removed_count = len(self.chunks) - len(remaining)
        if removed_count == 0:
            return 0
        self.chunks = []
        self._id_to_chunk = {}
        self.index = faiss.IndexFlatIP(self.dimension)
        for new_id, (_, chunk) in enumerate(remaining):
            self.chunks.append(chunk)
            self._id_to_chunk[new_id] = chunk
        return removed_count

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "wb") as f:
            pickle.dump({"chunks": self.chunks, "id_map": self._id_to_chunk}, f)

    @classmethod
    def load(cls, path: str, dimension: int) -> "VectorStore":
        store = cls(dimension=dimension)
        store.index = faiss.read_index(os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "rb") as f:
            data = pickle.load(f)
        store.chunks = data["chunks"]
        store._id_to_chunk = data["id_map"]
        return store
