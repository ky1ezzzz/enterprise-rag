"""Core domain schemas shared across ingestion, retrieval, generation, and evaluation."""

from typing import Any
from pydantic import BaseModel, Field


class DocumentSection(BaseModel):
    """A logical section extracted from a parsed enterprise document."""

    title: str = ""
    level: int = 0
    heading_path: list[str] = Field(default_factory=list)
    content: str
    page_numbers: list[int] = Field(default_factory=list)
    has_table: bool = False


class ParsedDocument(BaseModel):
    """Structured output produced by the document conversion stage."""

    doc_id: str
    filename: str
    source_path: str
    file_type: str
    markdown_text: str
    sections: list[DocumentSection] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParentChunk(BaseModel):
    """Coarse-grained parent chunk returned to the LLM for rich context."""

    parent_id: str
    doc_id: str
    filename: str
    heading_path: list[str] = Field(default_factory=list)
    content: str
    token_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChildChunk(BaseModel):
    """Fine-grained child chunk indexed in Qdrant and BM25 for precise matching."""

    chunk_id: str
    parent_id: str
    doc_id: str
    filename: str
    heading_path: list[str] = Field(default_factory=list)
    content: str
    token_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Unified retrieval result produced by Dense, BM25, RRF, or Reranker stages."""

    chunk_id: str
    parent_id: str
    doc_id: str
    filename: str
    heading_path: list[str] = Field(default_factory=list)
    child_content: str
    parent_content: str = ""
    score: float
    source: str = Field(description="Retrieval stage: dense | bm25 | rrf | rerank")
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """Source attribution attached to a generated answer."""

    index: int
    filename: str
    heading_path: list[str] = Field(default_factory=list)
    chunk_id: str
    parent_id: str
    score: float
    excerpt: str


class AnswerResponse(BaseModel):
    """End-to-end RAG response with traceable citations."""

    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_contexts: list[str] = Field(default_factory=list)
