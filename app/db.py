"""PostgreSQL + pgvector storage and vector similarity search for Procurement RAG."""

import json
from datetime import datetime, timezone
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Table,
    Text,
    create_engine,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from app.config import get_logger, get_settings
from app.models import Chunk, Document

logger = get_logger(__name__)

Base = declarative_base()


class DocumentRecord(Base):
    """PostgreSQL table definition for canonical documents."""

    __tablename__ = "documents"

    document_id = Column(String(255), primary_key=True)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(50), nullable=False)
    source_path = Column(Text, nullable=False)
    page_count = Column(Integer, default=1)
    element_count = Column(Integer, default=0)
    vendor = Column(String(255), nullable=True)
    metadata_json = Column("metadata", JSONB, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    chunks = relationship("ChunkRecord", back_populates="document", cascade="all, delete-orphan")


class ChunkRecord(Base):
    """PostgreSQL table definition for retrieval-ready chunks with pgvector embeddings."""

    __tablename__ = "chunks"

    chunk_id = Column(String(255), primary_key=True)
    document_id = Column(String(255), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False, index=True)
    content = Column(Text, nullable=False)
    element_ids = Column(ARRAY(String), default=list)
    element_types = Column(ARRAY(String), default=list)
    page_numbers = Column(ARRAY(Integer), default=list)
    start_page = Column(Integer, nullable=True)
    end_page = Column(Integer, nullable=True)
    char_count = Column(Integer, nullable=False)
    vendor = Column(String(255), nullable=True, index=True)
    document_type = Column(String(100), nullable=True, index=True)
    section = Column(Text, nullable=True, index=True)
    chunk_type = Column(String(50), default="paragraph")
    chunk_order = Column(Integer, default=0)
    parent_section = Column(Text, nullable=True)
    embedding = Column(Vector(384), nullable=True)
    embedding_model = Column(String(100), nullable=True)
    embedding_version = Column(String(50), nullable=True)
    metadata_json = Column("metadata", JSONB, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    document = relationship("DocumentRecord", back_populates="chunks")


# Define HNSW vector index using cosine similarity operator
Index(
    "chunks_embedding_hnsw_idx",
    ChunkRecord.embedding,
    postgresql_using="hnsw",
    postgresql_with={"m": 16, "ef_construction": 64},
    postgresql_ops={"embedding": "vector_cosine_ops"},
)


_engine = None
_SessionFactory = None


def get_engine():
    """Return cached SQLAlchemy engine."""
    global _engine
    if _engine is None:
        settings = get_settings()
        url = settings.effective_database_url
        _engine = create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=20)
    return _engine


def get_session():
    """Return a new SQLAlchemy database session."""
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(bind=get_engine(), expire_on_commit=False)
    return _SessionFactory()


def init_db() -> bool:
    """Initialize PostgreSQL database tables and pgvector HNSW index."""
    engine = get_engine()
    try:
        with engine.connect() as conn:
            # Enable pgvector extension
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            conn.commit()

        Base.metadata.create_all(engine)
        logger.info("PostgreSQL + pgvector schema initialized successfully.")
        return True
    except Exception as exc:
        logger.warning(f"Could not connect to PostgreSQL: {exc}. Ensure database is running.")
        return False


def save_document(doc: Document) -> bool:
    """Idempotently save or update a canonical Document record."""
    session = get_session()
    try:
        raw_pages = doc.metadata.data.get("page_count", "1")
        page_count = int(raw_pages) if str(raw_pages).isdigit() else 1
        element_count = len(doc.elements)
        vendor = doc.metadata.data.get("vendor")

        record = session.get(DocumentRecord, doc.document_id)
        if record is None:
            record = DocumentRecord(
                document_id=doc.document_id,
                filename=doc.filename,
                file_type=doc.file_type,
                source_path=str(doc.source_path),
                page_count=page_count,
                element_count=element_count,
                vendor=vendor,
                metadata_json=doc.metadata.data,
            )
            session.add(record)
        else:
            record.filename = doc.filename
            record.file_type = doc.file_type
            record.source_path = str(doc.source_path)
            record.page_count = page_count
            record.element_count = element_count
            record.vendor = vendor
            record.metadata_json = doc.metadata.data

        session.commit()
        return True
    except Exception as exc:
        session.rollback()
        logger.error(f"Failed to save document '{doc.document_id}' to database: {exc}")
        raise
    finally:
        session.close()


def save_chunks(chunks: list[Chunk]) -> int:
    """Idempotently save or update a batch of Chunks with embeddings."""
    if not chunks:
        return 0

    session = get_session()
    try:
        saved_count = 0
        for c in chunks:
            record = session.get(ChunkRecord, c.chunk_id)
            if record is None:
                record = ChunkRecord(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    content=c.content,
                    element_ids=c.element_ids,
                    element_types=[str(t) for t in c.element_types],
                    page_numbers=c.page_numbers,
                    start_page=c.start_page,
                    end_page=c.end_page,
                    char_count=c.char_count,
                    vendor=c.vendor,
                    document_type=c.document_type,
                    section=c.section,
                    chunk_type=c.chunk_type,
                    chunk_order=c.order,
                    parent_section=c.parent_section,
                    embedding=c.embedding,
                    embedding_model=c.embedding_model,
                    embedding_version=c.embedding_version,
                    metadata_json=c.metadata,
                )
                session.add(record)
            else:
                record.content = c.content
                record.element_ids = c.element_ids
                record.element_types = [str(t) for t in c.element_types]
                record.page_numbers = c.page_numbers
                record.start_page = c.start_page
                record.end_page = c.end_page
                record.char_count = c.char_count
                record.vendor = c.vendor
                record.document_type = c.document_type
                record.section = c.section
                record.chunk_type = c.chunk_type
                record.chunk_order = c.order
                record.parent_section = c.parent_section
                record.embedding = c.embedding
                record.embedding_model = c.embedding_model
                record.embedding_version = c.embedding_version
                record.metadata_json = c.metadata

            saved_count += 1

        session.commit()
        logger.info(f"Saved {saved_count} chunks to PostgreSQL.")
        return saved_count
    except Exception as exc:
        session.rollback()
        logger.error(f"Failed to save chunks to database: {exc}")
        raise
    finally:
        session.close()


def get_all_documents() -> list[dict[str, Any]]:
    """Retrieve all processed documents summary from database."""
    session = get_session()
    try:
        stmt = select(DocumentRecord).order_by(DocumentRecord.created_at.desc())
        docs = session.execute(stmt).scalars().all()
        return [
            {
                "document_id": d.document_id,
                "filename": d.filename,
                "file_type": d.file_type,
                "source_path": d.source_path,
                "page_count": d.page_count,
                "element_count": d.element_count,
                "vendor": d.vendor,
                "metadata": d.metadata_json or {},
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in docs
        ]
    except Exception as exc:
        logger.warning(f"Error fetching documents from PostgreSQL: {exc}")
        return []
    finally:
        session.close()


def get_chunks_for_document(document_id: str) -> list[dict[str, Any]]:
    """Retrieve all chunks for a given document ordered by chunk order."""
    session = get_session()
    try:
        stmt = (
            select(ChunkRecord)
            .where(ChunkRecord.document_id == document_id)
            .order_by(ChunkRecord.chunk_order.asc())
        )
        chunks = session.execute(stmt).scalars().all()
        return [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "content": c.content,
                "element_ids": c.element_ids,
                "element_types": c.element_types,
                "page_numbers": c.page_numbers,
                "start_page": c.start_page,
                "end_page": c.end_page,
                "char_count": c.char_count,
                "vendor": c.vendor,
                "document_type": c.document_type,
                "section": c.section,
                "chunk_type": c.chunk_type,
                "order": c.chunk_order,
                "parent_section": c.parent_section,
                "embedding": c.embedding,
                "embedding_model": c.embedding_model,
                "embedding_version": c.embedding_version,
                "metadata": c.metadata_json or {},
                "created_at": c.created_at.isoformat() if c.created_at else None,
            }
            for c in chunks
        ]
    except Exception as exc:
        logger.warning(f"Error fetching chunks for document '{document_id}': {exc}")
        return []
    finally:
        session.close()


def get_system_stats() -> dict[str, int]:
    """Return live system counts: documents, chunks, vectors, and vendors."""
    session = get_session()
    try:
        doc_count = session.query(func.count(DocumentRecord.document_id)).scalar() or 0
        chunk_count = session.query(func.count(ChunkRecord.chunk_id)).scalar() or 0
        vector_count = (
            session.query(func.count(ChunkRecord.chunk_id))
            .filter(ChunkRecord.embedding.isnot(None))
            .scalar()
            or 0
        )
        vendor_count = (
            session.query(func.count(func.distinct(ChunkRecord.vendor)))
            .filter(ChunkRecord.vendor.isnot(None))
            .scalar()
            or doc_count
        )

        return {
            "docs": int(doc_count),
            "chunks": int(chunk_count),
            "vectors": int(vector_count),
            "vendors": int(vendor_count),
        }
    except Exception as exc:
        logger.warning(f"Error reading system stats: {exc}")
        return {"docs": 0, "chunks": 0, "vectors": 0, "vendors": 0}
    finally:
        session.close()


def search_chunks(
    query_embedding: list[float],
    top_k: int = 5,
    filters: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Perform pgvector cosine similarity search (<=> operator) with optional metadata filters."""
    session = get_session()
    try:
        # Distance calculation using pgvector cosine distance: embedding <=> query_embedding
        distance_col = ChunkRecord.embedding.cosine_distance(query_embedding).label("distance")

        stmt = select(ChunkRecord, distance_col).where(ChunkRecord.embedding.isnot(None))

        # Apply metadata filters
        if filters:
            if "vendor" in filters and filters["vendor"]:
                stmt = stmt.where(ChunkRecord.vendor == filters["vendor"])
            if "document_id" in filters and filters["document_id"]:
                stmt = stmt.where(ChunkRecord.document_id == filters["document_id"])
            if "document_type" in filters and filters["document_type"]:
                stmt = stmt.where(ChunkRecord.document_type == filters["document_type"])
            if "section" in filters and filters["section"]:
                stmt = stmt.where(ChunkRecord.section.ilike(f"%{filters['section']}%"))

        stmt = stmt.order_by(distance_col.asc()).limit(top_k)
        results = session.execute(stmt).all()

        retrieved: list[dict[str, Any]] = []
        for chunk, dist in results:
            retrieved.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "content": chunk.content,
                    "vendor": chunk.vendor,
                    "document_type": chunk.document_type,
                    "section": chunk.section,
                    "page_numbers": chunk.page_numbers,
                    "start_page": chunk.start_page,
                    "end_page": chunk.end_page,
                    "chunk_type": chunk.chunk_type,
                    "distance": round(float(dist), 4) if dist is not None else None,
                    "similarity": round(1.0 - float(dist), 4) if dist is not None else None,
                    "metadata": chunk.metadata_json or {},
                }
            )

        return retrieved
    except Exception as exc:
        logger.error(f"Vector search failed: {exc}")
        return []
    finally:
        session.close()
