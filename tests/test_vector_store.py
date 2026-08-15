"""Unit tests for ChromaDB vector store, embeddings, and semantic retrieval."""

from pathlib import Path

import pytest

from app.models import Chunk, ElementType
from app.vector_store import (
    add_chunks,
    get_embedding_function,
    get_vector_store,
    reset_vector_store,
    search_chunks,
)


@pytest.fixture(autouse=True)
def clean_chroma_tmp(tmp_path: Path):
    """Fixture providing an isolated temporary directory for ChromaDB."""
    tmp_db = tmp_path / "chroma_test"
    reset_vector_store(collection_name="test_collection", persistent_dir=tmp_db)
    yield tmp_db
    reset_vector_store(collection_name="test_collection", persistent_dir=tmp_db)


def test_embedding_generation():
    """Verify sentence-transformers model generates valid embedding vectors."""
    embedding_fn = get_embedding_function()
    vectors = embedding_fn(["Procurement contract for software deliverables."])

    assert len(vectors) == 1
    assert len(vectors[0]) == 384  # all-MiniLM-L6-v2 dimension


def test_chromadb_insertion_and_count(clean_chroma_tmp: Path):
    """Verify chunks are successfully inserted into ChromaDB."""
    chunks = [
        Chunk(
            chunk_id="doc-chunk-0000",
            document_id="doc",
            content="Master Services Agreement payment terms are net 30 days.",
            element_ids=["e0"],
            element_types=[ElementType.PARAGRAPH],
            page_numbers=[1],
            start_page=1,
            end_page=1,
            char_count=55,
            metadata={"source_path": "/data/test.pdf", "parser": "llamaparse"},
        )
    ]

    added_count = add_chunks(
        chunks, collection_name="test_collection", persistent_dir=clean_chroma_tmp
    )
    assert added_count == 1

    col = get_vector_store("test_collection", persistent_dir=clean_chroma_tmp)
    assert col.count() == 1


def test_metadata_preservation_in_chromadb(clean_chroma_tmp: Path):
    """Verify all chunk metadata fields are accurately preserved in ChromaDB."""
    chunks = [
        Chunk(
            chunk_id="req-chunk-0001",
            document_id="procurement_req",
            content="Technical requirements specify iOS and Android smartphone app development.",
            element_ids=["e1", "e2"],
            element_types=[ElementType.HEADING, ElementType.PARAGRAPH],
            page_numbers=[3, 4],
            start_page=3,
            end_page=4,
            char_count=74,
            metadata={"source_path": "/data/raw/req.pdf", "parser": "llamaparse"},
        )
    ]

    add_chunks(chunks, collection_name="test_collection", persistent_dir=clean_chroma_tmp)

    results = search_chunks(
        "smartphone app requirements",
        top_k=1,
        collection_name="test_collection",
        persistent_dir=clean_chroma_tmp,
    )

    assert len(results) == 1
    item = results[0]
    assert item["chunk_id"] == "req-chunk-0001"
    assert item["document_id"] == "procurement_req"
    assert item["page_numbers"] == [3, 4]
    assert item["start_page"] == 3
    assert item["end_page"] == 4
    assert item["metadata"]["parser"] == "llamaparse"
    assert item["metadata"]["source_path"] == "/data/raw/req.pdf"


def test_semantic_retrieval(clean_chroma_tmp: Path):
    """Verify semantic similarity search ranks the most relevant chunk first."""
    chunks = [
        Chunk(
            chunk_id="chunk-payment",
            document_id="procurement_doc",
            content="Invoices must be submitted monthly and will be paid within net 30 days.",
            element_ids=["e0"],
            element_types=[ElementType.PARAGRAPH],
            page_numbers=[1],
            start_page=1,
            end_page=1,
            char_count=71,
        ),
        Chunk(
            chunk_id="chunk-safety",
            document_id="procurement_doc",
            content="Developing a smartphone application to enhance older driver safety and reduce collisions.",
            element_ids=["e1"],
            element_types=[ElementType.PARAGRAPH],
            page_numbers=[2],
            start_page=2,
            end_page=2,
            char_count=92,
        ),
    ]

    add_chunks(chunks, collection_name="test_collection", persistent_dir=clean_chroma_tmp)

    # Query about driver safety app
    results = search_chunks(
        "older driver safety application",
        top_k=2,
        collection_name="test_collection",
        persistent_dir=clean_chroma_tmp,
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "chunk-safety"
    assert "older driver safety" in results[0]["content"]


def test_empty_query_and_empty_store(clean_chroma_tmp: Path):
    """Verify search handles empty queries and empty collections gracefully."""
    # Empty collection query
    res1 = search_chunks(
        "test query",
        top_k=5,
        collection_name="test_collection",
        persistent_dir=clean_chroma_tmp,
    )
    assert res1 == []

    # Add a chunk
    add_chunks(
        [
            Chunk(
                chunk_id="c1",
                document_id="d1",
                content="Sample content",
                element_ids=["e0"],
                element_types=[ElementType.PARAGRAPH],
                page_numbers=[1],
                start_page=1,
                end_page=1,
                char_count=14,
            )
        ],
        collection_name="test_collection",
        persistent_dir=clean_chroma_tmp,
    )

    # Empty string query
    res2 = search_chunks(
        "   ",
        top_k=5,
        collection_name="test_collection",
        persistent_dir=clean_chroma_tmp,
    )
    assert res2 == []
