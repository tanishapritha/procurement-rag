"""Canonical document models for Procurement RAG ingestion."""

from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from pydantic import BaseModel, Field


class ElementType(StrEnum):
    """Supported document element types."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    IMAGE = "image"
    UNKNOWN = "unknown"


class ChunkType(StrEnum):
    """Supported chunk category types."""

    CLAUSE = "clause"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    SECTION = "section"
    LIST = "list"
    MIXED = "mixed"


class DocumentMetadata(BaseModel):
    """Key-value metadata attached to a canonical Document."""

    data: dict[str, str] = Field(default_factory=dict)


class DocumentElement(BaseModel):
    """A single structural element extracted from a document."""

    element_id: str
    document_id: str
    element_type: ElementType
    content: str
    order: int
    page_number: int | None = None
    section: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class Document(BaseModel):
    """Canonical representation of an ingested document."""

    document_id: str
    filename: str
    file_type: str
    source_path: Path
    metadata: DocumentMetadata
    elements: list[DocumentElement] = Field(default_factory=list)


class Chunk(BaseModel):
    """A retrieval-ready structural chunk derived from DocumentElements."""

    chunk_id: str
    document_id: str
    content: str
    element_ids: list[str] = Field(default_factory=list)
    element_types: list[ElementType] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    start_page: int | None = None
    end_page: int | None = None
    char_count: int
    vendor: str | None = None
    document_type: str | None = None
    section: str | None = None
    chunk_type: str = "paragraph"
    order: int = 0
    parent_section: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    embedding: list[float] | None = None
    embedding_model: str | None = None
    embedding_version: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
