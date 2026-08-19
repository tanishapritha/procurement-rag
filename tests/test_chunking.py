"""Comprehensive tests for structure-aware document chunking and comparison benchmarks."""

from pathlib import Path

import pytest

from app.chunking import (
    ChunkingConfig,
    chunk_document,
    compare_chunking_strategies,
    inspect_document_chunks,
    naive_fixed_chunk_document,
)
from app.models import ChunkType, Document, DocumentElement, DocumentMetadata, ElementType


# ── Helper Fixture ────────────────────────────────────────────────────────────

def create_sample_doc(tmp_path: Path, elements: list[DocumentElement], doc_id: str = "proc_doc") -> Document:
    return Document(
        document_id=doc_id,
        filename=f"{doc_id}.pdf",
        file_type="pdf",
        source_path=tmp_path / f"{doc_id}.pdf",
        metadata=DocumentMetadata(data={"parser": "llamaparse", "vendor": "Acme Corp"}),
        elements=elements,
    )


# ── 1. Normal Sections & Paragraph Grouping ───────────────────────────────────

def test_chunking_normal_sections(tmp_path: Path):
    """Verify normal headings and paragraphs are grouped into coherent structural units."""
    elements = [
        DocumentElement(
            element_id="e0",
            document_id="doc1",
            element_type=ElementType.HEADING,
            content="# Section 1: Scope of Work",
            order=0,
            page_number=1,
        ),
        DocumentElement(
            element_id="e1",
            document_id="doc1",
            element_type=ElementType.PARAGRAPH,
            content="The contractor shall provide cloud infrastructure support.",
            order=1,
            page_number=1,
        ),
        DocumentElement(
            element_id="e2",
            document_id="doc1",
            element_type=ElementType.PARAGRAPH,
            content="Support hours are 24x7x365 with 15-minute SLA.",
            order=2,
            page_number=1,
        ),
    ]

    doc = create_sample_doc(tmp_path, elements, "doc1")
    chunks = chunk_document(doc, max_chunk_chars=1200)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "doc1-chunk-0000"
    assert "# Section 1: Scope of Work" in chunk.content
    assert "cloud infrastructure" in chunk.content
    assert "24x7x365" in chunk.content
    assert chunk.section == "Section 1: Scope of Work"
    assert chunk.vendor == "Acme Corp"
    assert chunk.element_ids == ["e0", "e1", "e2"]


# ── 2. Nested Sections Hierarchy ──────────────────────────────────────────────

def test_chunking_nested_sections(tmp_path: Path):
    """Verify H1 and H2 nested headings maintain parent_section and sub_section context."""
    elements = [
        DocumentElement(
            element_id="e0",
            document_id="doc2",
            element_type=ElementType.HEADING,
            content="# Part I: Commercial Terms",
            order=0,
            page_number=1,
        ),
        DocumentElement(
            element_id="e1",
            document_id="doc2",
            element_type=ElementType.HEADING,
            content="## 1.1 Invoicing Schedule",
            order=1,
            page_number=1,
        ),
        DocumentElement(
            element_id="e2",
            document_id="doc2",
            element_type=ElementType.PARAGRAPH,
            content="Invoices shall be submitted monthly in arrears.",
            order=2,
            page_number=1,
        ),
    ]

    doc = create_sample_doc(tmp_path, elements, "doc2")
    chunks = chunk_document(doc, max_chunk_chars=1200)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.parent_section == "Part I: Commercial Terms"
    assert chunk.section == "1.1 Invoicing Schedule"
    assert chunk.chunk_type == ChunkType.CLAUSE


# ── 3. Long Clauses ───────────────────────────────────────────────────────────

def test_chunking_clause_detection(tmp_path: Path):
    """Verify legal clause numbers (e.g. 14.2 Termination) are identified and categorized as CLAUSE."""
    elements = [
        DocumentElement(
            element_id="e0",
            document_id="doc3",
            element_type=ElementType.HEADING,
            content="Section 14: Termination",
            order=0,
            page_number=3,
        ),
        DocumentElement(
            element_id="e1",
            document_id="doc3",
            element_type=ElementType.PARAGRAPH,
            content="14.1 Either party may terminate this agreement with 30 days written notice.",
            order=1,
            page_number=3,
        ),
    ]

    doc = create_sample_doc(tmp_path, elements, "doc3")
    chunks = chunk_document(doc)

    assert len(chunks) == 1
    assert chunks[0].chunk_type == ChunkType.CLAUSE
    assert "Termination" in chunks[0].content


# ── 4. Lists Preservation ─────────────────────────────────────────────────────

def test_chunking_lists(tmp_path: Path):
    """Verify list blocks are preserved and categorized as LIST."""
    elements = [
        DocumentElement(
            element_id="e0",
            document_id="doc4",
            element_type=ElementType.LIST,
            content="- Deliverable 1: Design Architecture\n- Deliverable 2: Automated Tests\n- Deliverable 3: Deployment",
            order=0,
            page_number=1,
        ),
    ]

    doc = create_sample_doc(tmp_path, elements, "doc4")
    chunks = chunk_document(doc)

    assert len(chunks) == 1
    assert chunks[0].chunk_type == ChunkType.LIST
    assert "Deliverable 1" in chunks[0].content
    assert "Deliverable 3" in chunks[0].content


# ── 5. Tables & Large Table Row Splitting with Header Retention ────────────────

def test_chunking_table_intact(tmp_path: Path):
    """Verify standard size tables remain intact as single TABLE chunks."""
    table_text = "| SKU | Description | Unit Price |\n|---|---|---|\n| A101 | Fiber Cable | $25.00 |\n| A102 | Patch Panel | $110.00 |"
    elements = [
        DocumentElement(
            element_id="e0",
            document_id="doc5",
            element_type=ElementType.TABLE,
            content=table_text,
            order=0,
            page_number=2,
            section="Pricing Matrix",
        ),
    ]

    doc = create_sample_doc(tmp_path, elements, "doc5")
    chunks = chunk_document(doc, max_chunk_chars=1200)

    assert len(chunks) == 1
    assert chunks[0].chunk_type == ChunkType.TABLE
    assert chunks[0].content == table_text
    assert chunks[0].section == "Pricing Matrix"


def test_chunking_large_table_repeats_headers(tmp_path: Path):
    """Verify large tables exceeding max_chunk_chars repeat table markdown headers on each sub-chunk."""
    header = "| Item ID | Description | Unit Price | Lead Time | Quantity |"
    sep = "|---|---|---|---|---|"
    rows = [f"| ITEM-{i:03d} | High Capacity Component #{i} | ${100+i}.00 | 14 Days | {i*10} |" for i in range(25)]
    full_table = "\n".join([header, sep] + rows)

    elements = [
        DocumentElement(
            element_id="e0",
            document_id="doc_big_table",
            element_type=ElementType.TABLE,
            content=full_table,
            order=0,
            page_number=5,
            section="Bill of Materials",
        ),
    ]

    doc = create_sample_doc(tmp_path, elements, "doc_big_table")
    chunks = chunk_document(doc, max_chunk_chars=500)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.chunk_type == ChunkType.TABLE
        # Header must be present in every sub-chunk
        assert "| Item ID | Description |" in chunk.content
        assert "|---|---|---|---|---|" in chunk.content
        assert chunk.section == "Bill of Materials"


# ── 6. Empty Elements & Whitespace ────────────────────────────────────────────

def test_chunking_empty_elements(tmp_path: Path):
    """Verify empty or whitespace-only elements produce no chunks."""
    elements = [
        DocumentElement(
            element_id="e0",
            document_id="doc_empty",
            element_type=ElementType.PARAGRAPH,
            content="   ",
            order=0,
        ),
        DocumentElement(
            element_id="e1",
            document_id="doc_empty",
            element_type=ElementType.PARAGRAPH,
            content="\n\t",
            order=1,
        ),
    ]

    doc = create_sample_doc(tmp_path, elements, "doc_empty")
    chunks = chunk_document(doc)
    assert len(chunks) == 0


# ── 7. Very Small Elements Accumulation ───────────────────────────────────────

def test_chunking_small_elements_accumulation(tmp_path: Path):
    """Verify small consecutive sentences are merged together up to min/max thresholds."""
    elements = [
        DocumentElement(element_id=f"e{i}", document_id="doc_sm", element_type=ElementType.PARAGRAPH, content=f"Sentence {i}.", order=i, page_number=1)
        for i in range(5)
    ]

    doc = create_sample_doc(tmp_path, elements, "doc_sm")
    chunks = chunk_document(doc, min_chunk_chars=100, max_chunk_chars=500)

    assert len(chunks) == 1
    assert "Sentence 0." in chunks[0].content
    assert "Sentence 4." in chunks[0].content
    assert len(chunks[0].element_ids) == 5


# ── 8. Oversized Elements Clean Splitting ─────────────────────────────────────

def test_chunking_oversized_elements_clean_splitting(tmp_path: Path):
    """Verify massive paragraphs are cleanly split without breaking mid-sentence."""
    long_para = "This is sentence one detailing primary terms. " * 30  # ~1380 chars

    elements = [
        DocumentElement(
            element_id="e0",
            document_id="doc_oversized",
            element_type=ElementType.PARAGRAPH,
            content=long_para,
            order=0,
            page_number=2,
            section="General Terms",
        ),
    ]

    doc = create_sample_doc(tmp_path, elements, "doc_oversized")
    chunks = chunk_document(doc, max_chunk_chars=400)

    assert len(chunks) >= 3
    for c in chunks:
        assert c.char_count <= 480
        assert c.section == "General Terms"
        assert "primary terms" in c.content


# ── 9. Metadata & Deterministic Ordering ──────────────────────────────────────

def test_chunking_deterministic_ids_and_order(tmp_path: Path):
    """Verify deterministic chunk IDs, 0-indexed sequential order, and page boundaries."""
    elements = [
        DocumentElement(element_id="e0", document_id="doc_det", element_type=ElementType.PARAGRAPH, content="Page 1 Content", order=0, page_number=1),
        DocumentElement(element_id="e1", document_id="doc_det", element_type=ElementType.PARAGRAPH, content="Page 2 Content", order=1, page_number=2),
    ]

    doc = create_sample_doc(tmp_path, elements, "doc_det")
    chunks = chunk_document(doc)

    assert len(chunks) == 1
    c = chunks[0]
    assert c.chunk_id == "doc_det-chunk-0000"
    assert c.order == 0
    assert c.start_page == 1
    assert c.end_page == 2
    assert c.page_numbers == [1, 2]
    assert c.metadata["source_path"] == str(doc.source_path)


# ── 10. Comparison Benchmark & Inspection Utilities ───────────────────────────

def test_compare_chunking_strategies(tmp_path: Path):
    """Verify benchmarking comparison utility computes metrics for naive vs structural."""
    elements = [
        DocumentElement(element_id="e0", document_id="bench_doc", element_type=ElementType.HEADING, content="# Master Agreement", order=0, page_number=1),
        DocumentElement(element_id="e1", document_id="bench_doc", element_type=ElementType.PARAGRAPH, content="Paragraph 1 content." * 10, order=1, page_number=1),
        DocumentElement(element_id="e2", document_id="bench_doc", element_type=ElementType.TABLE, content="| A | B |\n|---|---|\n| 1 | 2 |", order=2, page_number=1),
    ]

    doc = create_sample_doc(tmp_path, elements, "bench_doc")
    report = compare_chunking_strategies(doc)

    assert "structural" in report
    assert "naive" in report
    assert report["structural"]["chunk_count"] >= 1
    assert report["naive"]["chunk_count"] >= 1
    assert report["structural"]["sections_preserved"] >= 1
    assert report["structural"]["table_chunks_created"] == 1


def test_inspect_document_chunks(tmp_path: Path):
    """Verify debug inspection hierarchy returns Document -> Section -> Chunks."""
    elements = [
        DocumentElement(element_id="e0", document_id="insp_doc", element_type=ElementType.HEADING, content="# Security Policy", order=0, page_number=1),
        DocumentElement(element_id="e1", document_id="insp_doc", element_type=ElementType.PARAGRAPH, content="All data is encrypted at rest.", order=1, page_number=1),
    ]

    doc = create_sample_doc(tmp_path, elements, "insp_doc")
    chunks = chunk_document(doc)
    inspection = inspect_document_chunks(doc, chunks)

    assert inspection["document_id"] == "insp_doc"
    assert "Security Policy" in inspection["sections"]
    assert inspection["sections"]["Security Policy"]["chunk_count"] == 1
    assert len(inspection["sections"]["Security Policy"]["chunks"]) == 1
