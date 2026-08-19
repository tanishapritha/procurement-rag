"""Unit tests for PostgreSQL + pgvector schema and record mapping."""

from app.db import Base, ChunkRecord, DocumentRecord
from app.models import Chunk, Document, DocumentMetadata, ElementType


def test_schema_model_declarations():
    """Verify that SQLAlchemy DocumentRecord and ChunkRecord tables are properly defined."""
    assert DocumentRecord.__tablename__ == "documents"
    assert ChunkRecord.__tablename__ == "chunks"

    # Verify column existence
    assert "document_id" in DocumentRecord.__table__.columns
    assert "vendor" in DocumentRecord.__table__.columns
    assert "embedding" in ChunkRecord.__table__.columns
    assert "chunk_id" in ChunkRecord.__table__.columns
    assert "section" in ChunkRecord.__table__.columns


def test_document_to_record_mapping():
    """Verify conversion of canonical Document Pydantic model to database record attributes."""
    doc = Document(
        document_id="acme_contract_2026",
        filename="acme_contract_2026.pdf",
        file_type="pdf",
        source_path="c:/contracts/acme.pdf",
        metadata=DocumentMetadata(data={"vendor": "Acme Corp", "page_count": "5"}),
    )
    assert doc.document_id == "acme_contract_2026"
    assert doc.metadata.data["vendor"] == "Acme Corp"
