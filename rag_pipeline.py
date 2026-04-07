"""
rag_pipeline.py - Orchestrates the full RAG pipeline (dual-mode: OpenAI or local).
All existing public interfaces are preserved.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from document_loader import DocumentChunk, DocumentLoader
from embedding import VectorStore, create_embedding_model
from retriever import AdvancedRetriever, LLMAdapter

# ─────────────────────────────────────────────────────────────────────────────
# Data structures (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SourceReference:
    source: str
    page_number: int
    snippet: str
    relevance_score: float
    rerank_reason: str


@dataclass
class RAGResponse:
    answer: str
    sources: List[SourceReference]
    expanded_queries: List[str]
    retrieval_time_ms: float
    generation_time_ms: float
    chunk_count_retrieved: int


@dataclass
class ChatMessage:
    role: str
    content: str
    sources: Optional[List[SourceReference]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# System prompts (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

RAG_SYSTEM_PROMPT = """You are an expert document analyst and Q&A assistant. Your task is to answer questions accurately based ONLY on the provided document context.

CRITICAL RULES:
1. Answer ONLY based on the information in the <context> section. Do NOT use external knowledge.
2. If the context does not contain sufficient information to answer the question, clearly state: "The provided documents do not contain enough information to answer this question."
3. Be specific and precise. Quote relevant passages when helpful.
4. Structure your answer clearly. Use bullet points or numbered lists where appropriate.
5. If multiple sources support your answer, mention them.
6. Never hallucinate, speculate, or make up information not present in the context.
7. If asked about something partially covered, answer what is covered and note the limitations.

Response format:
- Lead with a direct, concise answer
- Provide supporting details from the context
- Note source documents when referencing specific facts"""

SUMMARY_SYSTEM_PROMPT = """You are an expert document summarizer. Create a comprehensive, well-structured summary of the provided document content.

Your summary should:
1. Start with a 2-3 sentence executive summary
2. Cover the main topics and key points
3. Note any important data, statistics, or conclusions
4. Be organized with clear sections if the document has multiple topics
5. Be accurate - only include what is explicitly stated in the document"""


# ─────────────────────────────────────────────────────────────────────────────
# LLM client factory
# ─────────────────────────────────────────────────────────────────────────────

def _build_llm_client(api_key: Optional[str], ollama_model: str = "mistral"):
    """
    Returns (client, model_name, backend_label).
    Priority: OpenAI key → Ollama → None (embedding-only local mode).
    """
    if api_key and api_key.strip().startswith("sk-"):
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        return client, None, "openai"  # model chosen per-call in pipeline

    # Try Ollama
    try:
        from openai import OpenAI as _OAI
        ollama_client = _OAI(base_url="http://localhost:11434/v1", api_key="ollama")
        # Quick health check
        ollama_client.models.list()
        return ollama_client, ollama_model, "ollama"
    except Exception:
        pass

    return None, None, "none"


# ─────────────────────────────────────────────────────────────────────────────
# RAGPipeline
# ─────────────────────────────────────────────────────────────────────────────

class RAGPipeline:
    """
    Central orchestrator. Dual-mode: OpenAI or free-local.
    All existing public methods and signatures are preserved.
    """

    def __init__(
        self,
        api_key: str = "",
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        retrieval_top_k: int = 15,
        rerank_top_k: int = 5,
        n_query_variants: int = 3,
        use_reranking: bool = True,
        use_multi_query: bool = True,
        use_hybrid: bool = True,
        ollama_model: str = "mistral",
    ):
        # ── Determine mode ──────────────────────────────────────────────────
        self.api_key = api_key or ""
        raw_client, detected_model, backend = _build_llm_client(self.api_key, ollama_model)

        if backend == "openai":
            self.mode = "openai"
            self.mode_label = "OpenAI  ·  High Accuracy"
            self.llm_model = llm_model
            self.client = raw_client
        elif backend == "ollama":
            self.mode = "ollama"
            self.mode_label = f"Local  ·  Ollama ({detected_model})"
            self.llm_model = detected_model
            self.client = raw_client
        else:
            self.mode = "local"
            self.mode_label = "Local  ·  Free Mode (no LLM)"
            self.llm_model = None
            self.client = None

        # ── Embedding model (auto-selects local if no key) ──────────────────
        self.embedding_model = create_embedding_model(
            api_key=self.api_key if self.mode == "openai" else None,
            openai_model=embedding_model,
        )

        # ── Core components ─────────────────────────────────────────────────
        self.doc_loader = DocumentLoader(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.vector_store = VectorStore(dimension=self.embedding_model.dimension)

        llm_adapter = (
            LLMAdapter(client=self.client, model=self.llm_model, backend=self.mode)
            if self.client is not None
            else None
        )

        self.retriever = AdvancedRetriever(
            vector_store=self.vector_store,
            embedding_model=self.embedding_model,
            openai_client=None,           # deprecated path; use llm_adapter
            llm_model=self.llm_model or "",
            n_query_variants=n_query_variants,
            retrieval_top_k=retrieval_top_k,
            rerank_top_k=rerank_top_k,
            use_reranking=use_reranking and self.client is not None,
            use_multi_query=use_multi_query and self.client is not None,
            use_hybrid=use_hybrid,
            llm_adapter=llm_adapter,
        )

        # ── State ────────────────────────────────────────────────────────────
        self.processed_documents: Dict[str, Dict] = {}
        self.chat_history: List[ChatMessage] = []
        self.config = {
            "embedding_model": self.embedding_model.display_name,
            "llm_model": self.llm_model or "none",
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "retrieval_top_k": retrieval_top_k,
            "rerank_top_k": rerank_top_k,
            "n_query_variants": n_query_variants,
            "use_reranking": use_reranking,
            "use_multi_query": use_multi_query,
            "use_hybrid": use_hybrid,
            "mode": self.mode,
        }

    # ── Document Management ──────────────────────────────────────────────────

    def ingest_document(self, file_bytes: bytes, filename: str, progress_callback=None) -> Dict:
        if filename in self.processed_documents:
            return {"status": "already_exists", "message": f"'{filename}' is already loaded.", "filename": filename}

        if progress_callback:
            progress_callback(0.2, f"Extracting text from {filename}...")
        chunks = self.doc_loader.load_file(file_bytes, filename)

        if not chunks:
            raise ValueError(f"No text could be extracted from '{filename}'.")

        if progress_callback:
            progress_callback(0.5, f"Generating embeddings for {len(chunks)} chunks...")
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedding_model.embed_texts(texts)

        if progress_callback:
            progress_callback(0.85, "Indexing in vector store...")
        self.vector_store.add_chunks(chunks, embeddings)

        metadata = {
            "filename": filename,
            "chunk_count": len(chunks),
            "total_chars": sum(len(c.content) for c in chunks),
            "pages": max((c.page_number for c in chunks), default=1),
            "file_type": chunks[0].metadata.get("file_type", "unknown"),
        }
        self.processed_documents[filename] = metadata

        if progress_callback:
            progress_callback(1.0, "Done!")

        return {"status": "success", **metadata}

    def remove_document(self, filename: str) -> bool:
        if filename not in self.processed_documents:
            return False
        self.vector_store.remove_source(filename)
        del self.processed_documents[filename]
        return True

    # ── Q&A ─────────────────────────────────────────────────────────────────

    def query(
        self,
        user_question: str,
        filter_source: Optional[str] = None,
        stream: bool = False,
    ) -> RAGResponse:
        if self.vector_store.total_chunks == 0:
            raise ValueError("No documents loaded. Please upload documents first.")

        t0 = time.time()
        retrieved = self.retriever.retrieve(query=user_question, filter_source=filter_source)
        retrieval_ms = (time.time() - t0) * 1000

        expanded_queries = self.retriever.get_expanded_queries(user_question)

        if not retrieved:
            return RAGResponse(
                answer="I could not find any relevant information in the loaded documents to answer your question.",
                sources=[],
                expanded_queries=expanded_queries,
                retrieval_time_ms=retrieval_ms,
                generation_time_ms=0,
                chunk_count_retrieved=0,
            )

        context_text, source_refs = self._build_context(retrieved)
        messages = self._build_messages(user_question, context_text)

        t1 = time.time()
        answer = self._generate(messages)
        generation_ms = (time.time() - t1) * 1000

        self.chat_history.append(ChatMessage(role="user", content=user_question))
        self.chat_history.append(ChatMessage(
            role="assistant",
            content=answer,
            sources=source_refs,
            metadata={"retrieval_time_ms": retrieval_ms, "generation_time_ms": generation_ms, "expanded_queries": expanded_queries},
        ))

        return RAGResponse(
            answer=answer,
            sources=source_refs,
            expanded_queries=expanded_queries,
            retrieval_time_ms=retrieval_ms,
            generation_time_ms=generation_ms,
            chunk_count_retrieved=len(retrieved),
        )

    def _generate(self, messages: List[Dict]) -> str:
        """Generate answer. Returns context-only summary if no LLM available."""
        if self.client is None:
            # No LLM — synthesise a basic answer from context snippets
            context_block = next(
                (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
            )
            # Extract the context section
            import re as _re
            ctx_match = _re.search(r"<context>(.*?)</context>", context_block, _re.DOTALL)
            if ctx_match:
                ctx = ctx_match.group(1).strip()[:2000]
                return (
                    "**[Local mode — no LLM available]**\n\n"
                    "Below are the most relevant passages retrieved from your documents:\n\n"
                    + ctx
                )
            return "No relevant context found."

        try:
            response = self.client.chat.completions.create(
                model=self.llm_model,
                messages=messages,
                temperature=0.1,
                max_tokens=2000,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"⚠️ Generation error: {e}"

    def _build_context(self, retrieved: List[Tuple]) -> Tuple[str, List[SourceReference]]:
        context_parts, source_refs = [], []
        for i, (chunk, score, reason) in enumerate(retrieved):
            context_parts.append(f"[Source {i+1}: {chunk.source}, Page {chunk.page_number}]\n{chunk.content}")
            source_refs.append(SourceReference(
                source=chunk.source,
                page_number=chunk.page_number,
                snippet=chunk.content[:400] + ("..." if len(chunk.content) > 400 else ""),
                relevance_score=score,
                rerank_reason=reason,
            ))
        return "\n\n---\n\n".join(context_parts), source_refs

    def _build_messages(self, question: str, context: str) -> List[Dict]:
        messages = [{"role": "system", "content": RAG_SYSTEM_PROMPT}]
        history_window = self.chat_history[-6:]
        for msg in history_window:
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": f"<context>\n{context}\n</context>\n\nQuestion: {question}"})
        return messages

    # ── Summarization ────────────────────────────────────────────────────────

    def summarize_document(self, filename: str) -> str:
        if filename not in self.processed_documents:
            raise ValueError(f"Document '{filename}' not found.")
        chunks = self.vector_store.get_chunks_by_source(filename)
        if not chunks:
            raise ValueError(f"No chunks found for '{filename}'.")

        content_parts, total_chars = [], 0
        for chunk in chunks:
            content_parts.append(chunk.content)
            total_chars += len(chunk.content)
            if total_chars >= 4000:
                break
        content = "\n\n".join(content_parts)

        if self.client is None:
            return f"**[Local mode — no LLM]**\n\nFirst extracted content from *{filename}*:\n\n{content[:1500]}..."

        response = self.client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": f"Document: {filename}\n\nContent:\n{content}\n\nProvide a comprehensive summary:"},
            ],
            temperature=0.3,
            max_tokens=1000,
        )
        return response.choices[0].message.content.strip()

    # ── History & State ──────────────────────────────────────────────────────

    def clear_history(self) -> None:
        self.chat_history.clear()

    def get_stats(self) -> Dict:
        return {
            "total_chunks": self.vector_store.total_chunks,
            "total_documents": len(self.processed_documents),
            "documents": list(self.processed_documents.values()),
            "config": self.config,
            "mode": self.mode,
            "mode_label": self.mode_label,
        }
