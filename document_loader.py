"""
document_loader.py - Handles document ingestion, text extraction, and semantic chunking.
Supports PDF (via PyMuPDF) and plain text files.
"""

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF


@dataclass
class DocumentChunk:
    """Represents a single semantic chunk extracted from a document."""
    content: str
    source: str
    page_number: int
    chunk_index: int
    total_chunks: int
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "content": self.content,
            "source": self.source,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "metadata": self.metadata,
        }


class SemanticChunker:
    """
    Intelligent semantic chunker that respects sentence and paragraph boundaries.
    Uses sliding window with overlap to preserve context across chunks.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        min_chunk_size: int = 100,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using regex, preserving structure."""
        sentence_endings = re.compile(
            r'(?<=[.!?])\s+(?=[A-Z])|(?<=\n)\n+|(?<=[.!?])\s*\n'
        )
        sentences = sentence_endings.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs by blank lines."""
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]

    def chunk_text(self, text: str, source: str, page_number: int = 0) -> List[DocumentChunk]:
        """
        Chunk text semantically: prefer paragraph boundaries, then sentence boundaries.
        Falls back to character-level splitting only when necessary.
        """
        if not text or len(text.strip()) < self.min_chunk_size:
            if text.strip():
                return [DocumentChunk(
                    content=text.strip(),
                    source=source,
                    page_number=page_number,
                    chunk_index=0,
                    total_chunks=1,
                )]
            return []

        paragraphs = self._split_into_paragraphs(text)
        raw_chunks = self._merge_paragraphs_into_chunks(paragraphs)

        chunks = []
        for i, chunk_text in enumerate(raw_chunks):
            if len(chunk_text.strip()) >= self.min_chunk_size:
                chunks.append(DocumentChunk(
                    content=chunk_text.strip(),
                    source=source,
                    page_number=page_number,
                    chunk_index=i,
                    total_chunks=len(raw_chunks),
                ))

        # Update total_chunks after filtering
        for chunk in chunks:
            chunk.total_chunks = len(chunks)

        return chunks

    def _merge_paragraphs_into_chunks(self, paragraphs: List[str]) -> List[str]:
        """Merge paragraphs into chunks respecting size limits, with overlap."""
        chunks = []
        current_chunk = ""
        overlap_buffer = ""

        for para in paragraphs:
            # If adding this paragraph exceeds chunk size, save current and start new
            if current_chunk and len(current_chunk) + len(para) + 2 > self.chunk_size:
                chunks.append(current_chunk.strip())
                # Create overlap from end of current chunk
                overlap_buffer = self._get_overlap_text(current_chunk)
                current_chunk = overlap_buffer + "\n\n" + para if overlap_buffer else para
            else:
                current_chunk = current_chunk + "\n\n" + para if current_chunk else para

            # Handle paragraphs that are themselves too long
            if len(current_chunk) > self.chunk_size * 1.5:
                sentences = self._split_into_sentences(current_chunk)
                current_chunk = ""
                for sentence in sentences:
                    if current_chunk and len(current_chunk) + len(sentence) > self.chunk_size:
                        chunks.append(current_chunk.strip())
                        overlap_buffer = self._get_overlap_text(current_chunk)
                        current_chunk = overlap_buffer + " " + sentence if overlap_buffer else sentence
                    else:
                        current_chunk = current_chunk + " " + sentence if current_chunk else sentence

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks

    def _get_overlap_text(self, text: str) -> str:
        """Extract the last `chunk_overlap` characters, respecting sentence boundaries."""
        if len(text) <= self.chunk_overlap:
            return text
        overlap_start = text[-self.chunk_overlap:]
        # Find the first sentence boundary in the overlap
        match = re.search(r'[.!?]\s+', overlap_start)
        if match:
            return overlap_start[match.end():]
        return overlap_start


class DocumentLoader:
    """
    Loads documents from file-like objects or paths.
    Supports PDF (multi-page with per-page extraction) and plain text.
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        self.chunker = SemanticChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def load_pdf(self, file_bytes: bytes, filename: str) -> List[DocumentChunk]:
        """Extract text from a PDF file page by page, then chunk each page."""
        chunks = []
        try:
            pdf_document = fitz.open(stream=file_bytes, filetype="pdf")
            global_chunk_idx = 0

            for page_num in range(len(pdf_document)):
                page = pdf_document[page_num]
                text = page.get_text("text")

                if not text.strip():
                    continue

                page_chunks = self.chunker.chunk_text(
                    text=text,
                    source=filename,
                    page_number=page_num + 1,
                )
                for chunk in page_chunks:
                    chunk.chunk_index = global_chunk_idx
                    chunk.metadata["file_type"] = "pdf"
                    chunk.metadata["total_pages"] = len(pdf_document)
                    global_chunk_idx += 1
                    chunks.append(chunk)

            pdf_document.close()

            # Update total_chunks across all pages
            for chunk in chunks:
                chunk.total_chunks = len(chunks)

        except Exception as e:
            raise ValueError(f"Failed to process PDF '{filename}': {e}")

        return chunks

    def load_text(self, file_bytes: bytes, filename: str) -> List[DocumentChunk]:
        """Load and chunk a plain text file."""
        try:
            text = file_bytes.decode("utf-8", errors="replace")
        except Exception as e:
            raise ValueError(f"Failed to decode text file '{filename}': {e}")

        chunks = self.chunker.chunk_text(
            text=text,
            source=filename,
            page_number=1,
        )
        for chunk in chunks:
            chunk.metadata["file_type"] = "text"

        return chunks

    def load_file(self, file_bytes: bytes, filename: str) -> List[DocumentChunk]:
        """Dispatch loading based on file extension."""
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            return self.load_pdf(file_bytes, filename)
        elif ext in (".txt", ".md", ".rst"):
            return self.load_text(file_bytes, filename)
        else:
            raise ValueError(f"Unsupported file type: '{ext}'. Supported: .pdf, .txt, .md, .rst")

    def get_document_summary_text(self, chunks: List[DocumentChunk], max_chars: int = 3000) -> str:
        """Concatenate first N chars of document chunks for summarization."""
        combined = ""
        for chunk in chunks:
            combined += chunk.content + "\n\n"
            if len(combined) >= max_chars:
                break
        return combined[:max_chars]
