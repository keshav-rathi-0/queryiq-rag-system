"""
retriever.py - Advanced retrieval pipeline.
Dual-mode: uses OpenAI client OR falls back gracefully (skips LLM steps) in local mode.
Core logic (RRF, hybrid, reranking) is unchanged.
"""

import json
import re
from collections import defaultdict
from typing import List, Optional, Tuple

import numpy as np

from document_loader import DocumentChunk
from embedding import VectorStore


# ─────────────────────────────────────────────────────────────────────────────
# Prompt templates (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

MULTI_QUERY_PROMPT = """You are an expert at reformulating search queries to improve document retrieval.

Given the user's original question, generate {n} distinct variations of the query.
Each variation should:
- Approach the question from a different angle
- Use different vocabulary and phrasing
- Capture different aspects of what the user wants to know
- Be concise and specific

Return ONLY a JSON array of strings. No explanation, no preamble.

Original question: {query}

JSON array of {n} query variations:"""

RERANK_PROMPT = """You are a relevance scoring expert. Score how relevant the document chunk is to the query.

Query: {query}

Document chunk:
\"\"\"
{chunk}
\"\"\"

Score the relevance from 0.0 to 1.0 where:
- 1.0 = Directly and completely answers the query
- 0.7-0.9 = Highly relevant, contains key information
- 0.4-0.6 = Partially relevant, some useful information
- 0.1-0.3 = Marginally relevant, tangentially related
- 0.0 = Completely irrelevant

Return ONLY a JSON object: {{"score": <float>, "reason": "<one sentence>"}}"""


# ─────────────────────────────────────────────────────────────────────────────
# LLM adapter — wraps OpenAI-compatible client OR Ollama
# ─────────────────────────────────────────────────────────────────────────────

class LLMAdapter:
    """
    Thin adapter that normalises chat completions across:
      - OpenAI API
      - Ollama (local, OpenAI-compatible REST)
    Falls back silently if unavailable.
    """

    def __init__(self, client, model: str, backend: str = "openai"):
        self.client = client
        self.model = model
        self.backend = backend  # "openai" | "ollama"

    def chat(self, messages: List[dict], temperature: float = 0.0, max_tokens: int = 512) -> str:
        """Return assistant text content or empty string on failure."""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            return ""


# ─────────────────────────────────────────────────────────────────────────────
# Multi-Query Expander
# ─────────────────────────────────────────────────────────────────────────────

class MultiQueryExpander:
    """Generates multiple semantic query variations. Gracefully skips if no LLM."""

    def __init__(self, llm: Optional[LLMAdapter] = None, n_queries: int = 3):
        self.llm = llm
        self.n_queries = n_queries

    def expand(self, query: str) -> List[str]:
        if self.llm is None:
            return [query]
        try:
            raw = self.llm.chat(
                messages=[{"role": "user", "content": MULTI_QUERY_PROMPT.format(query=query, n=self.n_queries)}],
                temperature=0.7,
                max_tokens=500,
            )
            raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
            variants = json.loads(raw)
            if not isinstance(variants, list):
                variants = []
        except Exception:
            variants = []

        all_queries = [query] + [v for v in variants if isinstance(v, str) and v.strip()]
        seen, unique = set(), []
        for q in all_queries:
            key = q.strip().lower()
            if key not in seen:
                seen.add(key)
                unique.append(q.strip())
        return unique


# ─────────────────────────────────────────────────────────────────────────────
# LLM Reranker
# ─────────────────────────────────────────────────────────────────────────────

class LLMReranker:
    """Cross-encoder reranker. Skips LLM scoring if no client available."""

    def __init__(self, llm: Optional[LLMAdapter] = None, top_k: int = 5, batch_size: int = 10):
        self.llm = llm
        self.top_k = top_k
        self.batch_size = batch_size

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[DocumentChunk, float]],
    ) -> List[Tuple[DocumentChunk, float, str]]:
        if not candidates:
            return []
        if self.llm is None:
            # No LLM — just pass through with embedding score
            return [
                (chunk, score, "Ranked by semantic similarity (local mode)")
                for chunk, score in candidates[: self.top_k]
            ]

        to_score = candidates[: min(len(candidates), self.batch_size)]
        reranked = []
        for chunk, emb_score in to_score:
            llm_score, reason = self._score_chunk(query, chunk.content)
            blended = 0.7 * llm_score + 0.3 * emb_score
            reranked.append((chunk, blended, reason))

        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked[: self.top_k]

    def _score_chunk(self, query: str, chunk_text: str) -> Tuple[float, str]:
        truncated = chunk_text[:1200] + ("..." if len(chunk_text) > 1200 else "")
        try:
            raw = self.llm.chat(
                messages=[{"role": "user", "content": RERANK_PROMPT.format(query=query, chunk=truncated)}],
                temperature=0.0,
                max_tokens=100,
            )
            raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
            data = json.loads(raw)
            score = float(data.get("score", 0.5))
            reason = str(data.get("reason", ""))
            return max(0.0, min(1.0, score)), reason
        except Exception:
            return 0.5, "Score unavailable"


# ─────────────────────────────────────────────────────────────────────────────
# BM25-style keyword scorer (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

class KeywordScorer:
    def __init__(self):
        self._stopwords = {
            "a","an","the","is","it","in","on","at","to","for","of","and","or",
            "but","with","by","from","as","are","was","were","be","been","being",
            "have","has","had","do","does","did","will","would","could","should",
            "may","might","this","that","these","those","i","you","he","she","we",
            "they","what","which","who","how","when","where","why","can","not","no","yes",
        }

    def _tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r'\b[a-z0-9]+\b', text.lower())
        return [t for t in tokens if t not in self._stopwords and len(t) > 2]

    def score(self, query: str, chunk_text: str) -> float:
        query_tokens = set(self._tokenize(query))
        chunk_tokens = self._tokenize(chunk_text)
        if not query_tokens or not chunk_tokens:
            return 0.0
        chunk_token_set = set(chunk_tokens)
        matches = sum(1 for t in query_tokens if t in chunk_token_set)
        if query.lower() in chunk_text.lower():
            matches += len(query_tokens)
        return min(1.0, matches / (len(query_tokens) + 1e-6))


# ─────────────────────────────────────────────────────────────────────────────
# AdvancedRetriever (interface unchanged — rag_pipeline.py imports this)
# ─────────────────────────────────────────────────────────────────────────────

class AdvancedRetriever:
    """
    Full advanced retrieval pipeline — dual-mode compatible.
    Accepts an optional LLMAdapter; degrades gracefully without one.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model,                 # OpenAIEmbeddingModel or LocalEmbeddingModel
        openai_client=None,              # kept for backward-compat; use llm_adapter instead
        llm_model: str = "gpt-4o-mini",
        n_query_variants: int = 3,
        retrieval_top_k: int = 15,
        rerank_top_k: int = 5,
        use_reranking: bool = True,
        use_multi_query: bool = True,
        use_hybrid: bool = True,
        llm_adapter: Optional[LLMAdapter] = None,  # explicit dual-mode handle
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.retrieval_top_k = retrieval_top_k
        self.rerank_top_k = rerank_top_k
        self.use_reranking = use_reranking
        self.use_multi_query = use_multi_query
        self.use_hybrid = use_hybrid

        # Build LLM adapter from openai_client if not provided directly
        if llm_adapter is None and openai_client is not None:
            llm_adapter = LLMAdapter(client=openai_client, model=llm_model, backend="openai")

        self.llm_adapter = llm_adapter  # may be None in pure-local mode
        self.query_expander = MultiQueryExpander(llm=llm_adapter, n_queries=n_query_variants)
        self.reranker = LLMReranker(llm=llm_adapter, top_k=rerank_top_k)
        self.keyword_scorer = KeywordScorer()

    def retrieve(
        self,
        query: str,
        filter_source: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float, str]]:
        if self.vector_store.total_chunks == 0:
            return []

        queries = self.query_expander.expand(query) if self.use_multi_query else [query]
        all_candidates = self._multi_query_retrieve(queries, filter_source)

        if self.use_hybrid:
            all_candidates = self._apply_hybrid_scoring(query, all_candidates)

        if self.use_reranking and all_candidates:
            results = self.reranker.rerank(query, all_candidates)
        else:
            results = [
                (chunk, score, "Retrieved via semantic similarity")
                for chunk, score in all_candidates[: self.rerank_top_k]
            ]

        return results

    def _multi_query_retrieve(
        self,
        queries: List[str],
        filter_source: Optional[str],
    ) -> List[Tuple[DocumentChunk, float]]:
        RRF_K = 60
        chunk_scores: dict = defaultdict(float)
        chunk_map: dict = {}

        for query in queries:
            query_embedding = self.embedding_model.embed_query(query)
            candidates = self.vector_store.search(query_embedding, top_k=self.retrieval_top_k)
            if filter_source:
                candidates = [(c, s) for c, s in candidates if c.source == filter_source]
            for rank, (chunk, emb_score) in enumerate(candidates):
                key = f"{chunk.source}::{chunk.chunk_index}"
                chunk_scores[key] += 1.0 / (RRF_K + rank + 1)
                if key not in chunk_map or emb_score > chunk_map[key][1]:
                    chunk_map[key] = (chunk, emb_score)

        if not chunk_map:
            return []

        max_rrf = max(chunk_scores.values())
        merged = []
        for key, (chunk, emb_score) in chunk_map.items():
            rrf = chunk_scores[key] / max_rrf
            blended = 0.6 * rrf + 0.4 * emb_score
            merged.append((chunk, blended))

        merged.sort(key=lambda x: x[1], reverse=True)
        return merged[: self.retrieval_top_k]

    def _apply_hybrid_scoring(
        self,
        query: str,
        candidates: List[Tuple[DocumentChunk, float]],
    ) -> List[Tuple[DocumentChunk, float]]:
        rescored = []
        for chunk, dense_score in candidates:
            keyword_score = self.keyword_scorer.score(query, chunk.content)
            hybrid_score = 0.75 * dense_score + 0.25 * keyword_score
            rescored.append((chunk, hybrid_score))
        rescored.sort(key=lambda x: x[1], reverse=True)
        return rescored

    def get_expanded_queries(self, query: str) -> List[str]:
        if self.use_multi_query:
            return self.query_expander.expand(query)
        return [query]
