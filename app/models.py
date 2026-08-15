"""Canonical document models for Procurement RAG ingestion."""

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
    metadata: dict[str, str] = Field(default_factory=dict)

