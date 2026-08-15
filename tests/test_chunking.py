"""Unit tests for structure-aware document chunking."""

from pathlib import Path

from app.chunking import chunk_document
from app.models import Document, DocumentElement, DocumentMetadata, ElementType


def test_chunking_normal_paragraphs(tmp_path: Path):
    """Normal paragraphs are chunked and combined up to max length."""
    pdf_path = tmp_path / "test.pdf"

    elements = [
        DocumentElement(
            element_id="doc-p1-e0",
            document_id="doc",
            element_type=ElementType.PARAGRAPH,
            content="First paragraph describing procurement scope.",
            order=0,
            page_number=1,
        ),
        DocumentElement(
            element_id="doc-p1-e1",
            document_id="doc",
            element_type=ElementType.PARAGRAPH,
            content="Second paragraph detailing vendor requirements.",
            order=1,
            page_number=1,
        ),
    ]

    doc = Document(
        document_id="doc",
        filename="test.pdf",
        file_type="pdf",
        source_path=pdf_path,
        metadata=DocumentMetadata(data={"parser": "llamaparse"}),
        elements=elements,
    )

    chunks = chunk_document(doc, max_chunk_chars=1200)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.document_id == "doc"
    assert chunk.chunk_id == "doc-chunk-0000"
    assert "First paragraph" in chunk.content
    assert "Second paragraph" in chunk.content
    assert chunk.element_ids == ["doc-p1-e0", "doc-p1-e1"]
    assert chunk.element_types == [ElementType.PARAGRAPH, ElementType.PARAGRAPH]
    assert chunk.page_numbers == [1]


def test_chunking_heading_plus_paragraph(tmp_path: Path):
    """Heading remains attached to following paragraph content."""
    pdf_path = tmp_path / "test.pdf"

    elements = [
        DocumentElement(
            element_id="doc-p1-e0",
            document_id="doc",
            element_type=ElementType.HEADING,
            content="# Section 1: Introduction",
            order=0,
            page_number=1,
        ),
        DocumentElement(
            element_id="doc-p1-e1",
            document_id="doc",
            element_type=ElementType.PARAGRAPH,
            content="This section introduces the scope of work.",
            order=1,
            page_number=1,
        ),
    ]

    doc = Document(
        document_id="doc",
        filename="test.pdf",
        file_type="pdf",
        source_path=pdf_path,
        metadata=DocumentMetadata(data={"parser": "llamaparse"}),
        elements=elements,
    )

    chunks = chunk_document(doc)

    assert len(chunks) == 1
    assert "# Section 1: Introduction" in chunks[0].content
    assert "introduces the scope" in chunks[0].content
    assert chunks[0].element_types == [ElementType.HEADING, ElementType.PARAGRAPH]


def test_chunking_lists(tmp_path: Path):
    """List elements are preserved and grouped correctly."""
    pdf_path = tmp_path / "test.pdf"

    elements = [
        DocumentElement(
            element_id="doc-p1-e0",
            document_id="doc",
            element_type=ElementType.LIST,
            content="- Deliverable 1: Design Specification\n- Deliverable 2: Code Architecture",
            order=0,
            page_number=1,
        ),
    ]

    doc = Document(
        document_id="doc",
        filename="test.pdf",
        file_type="pdf",
        source_path=pdf_path,
        metadata=DocumentMetadata(data={"parser": "llamaparse"}),
        elements=elements,
    )

    chunks = chunk_document(doc)

    assert len(chunks) == 1
    assert ElementType.LIST in chunks[0].element_types
    assert "Deliverable 1" in chunks[0].content


def test_chunking_table(tmp_path: Path):
    """Tables are kept intact as standalone chunks when under max character limit."""
    pdf_path = tmp_path / "test.pdf"

    table_content = "| Task | Due Date |\n|---|---|\n| Kickoff | Week 1 |\n| Review | Week 4 |"

    elements = [
        DocumentElement(
            element_id="doc-p1-e0",
            document_id="doc",
            element_type=ElementType.TABLE,
            content=table_content,
            order=0,
            page_number=2,
        ),
    ]

    doc = Document(
        document_id="doc",
        filename="test.pdf",
        file_type="pdf",
        source_path=pdf_path,
        metadata=DocumentMetadata(data={"parser": "llamaparse"}),
        elements=elements,
    )

    chunks = chunk_document(doc, max_chunk_chars=1200)

    assert len(chunks) == 1
    assert chunks[0].element_types == [ElementType.TABLE]
    assert chunks[0].content == table_content
    assert chunks[0].page_numbers == [2]


def test_chunking_page_boundaries(tmp_path: Path):
    """Chunk spanning multiple pages preserves all page numbers, start_page, and end_page."""
    pdf_path = tmp_path / "test.pdf"

    elements = [
        DocumentElement(
            element_id="doc-p1-e0",
            document_id="doc",
            element_type=ElementType.PARAGRAPH,
            content="Content on page 1.",
            order=0,
            page_number=1,
        ),
        DocumentElement(
            element_id="doc-p2-e1",
            document_id="doc",
            element_type=ElementType.PARAGRAPH,
            content="Content on page 2.",
            order=1,
            page_number=2,
        ),
    ]

    doc = Document(
        document_id="doc",
        filename="test.pdf",
        file_type="pdf",
        source_path=pdf_path,
        metadata=DocumentMetadata(data={"parser": "llamaparse"}),
        elements=elements,
    )

    chunks = chunk_document(doc, max_chunk_chars=1200)

    assert len(chunks) == 1
    assert chunks[0].page_numbers == [1, 2]
    assert chunks[0].start_page == 1
    assert chunks[0].end_page == 2


def test_chunking_metadata_provenance(tmp_path: Path):
    """Metadata dictionary traces back source path, parser, element count, and type."""
    pdf_path = tmp_path / "test.pdf"

    elements = [
        DocumentElement(
            element_id="doc-p1-e0",
            document_id="doc",
            element_type=ElementType.PARAGRAPH,
            content="Sample provenance test paragraph.",
            order=0,
            page_number=1,
        ),
    ]

    doc = Document(
        document_id="doc",
        filename="test.pdf",
        file_type="pdf",
        source_path=pdf_path,
        metadata=DocumentMetadata(data={"parser": "llamaparse"}),
        elements=elements,
    )

    chunks = chunk_document(doc)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.metadata["source_path"] == str(pdf_path)
    assert chunk.metadata["parser"] == "llamaparse"
    assert chunk.metadata["element_count"] == "1"
    assert chunk.metadata["primary_element_type"] == ElementType.PARAGRAPH


def test_chunking_empty_elements(tmp_path: Path):
    """Empty or whitespace-only elements are safely ignored."""
    pdf_path = tmp_path / "test.pdf"

    elements = [
        DocumentElement(
            element_id="doc-p1-e0",
            document_id="doc",
            element_type=ElementType.PARAGRAPH,
            content="   ",
            order=0,
            page_number=1,
        ),
        DocumentElement(
            element_id="doc-p1-e1",
            document_id="doc",
            element_type=ElementType.PARAGRAPH,
            content="",
            order=1,
            page_number=1,
        ),
    ]

    doc = Document(
        document_id="doc",
        filename="test.pdf",
        file_type="pdf",
        source_path=pdf_path,
        metadata=DocumentMetadata(data={"parser": "llamaparse"}),
        elements=elements,
    )

    chunks = chunk_document(doc)
    assert len(chunks) == 0


def test_chunking_very_large_content(tmp_path: Path):
    """Very large content exceeding max_chunk_chars is cleanly split into sub-chunks."""
    pdf_path = tmp_path / "test.pdf"

    # Create content larger than max_chunk_chars (500 chars limit for test)
    large_text = "Line " + "\nLine ".join(f"number {i} with additional detail text." for i in range(100))

    elements = [
        DocumentElement(
            element_id="doc-p1-e0",
            document_id="doc",
            element_type=ElementType.PARAGRAPH,
            content=large_text,
            order=0,
            page_number=1,
        ),
    ]

    doc = Document(
        document_id="doc",
        filename="test.pdf",
        file_type="pdf",
        source_path=pdf_path,
        metadata=DocumentMetadata(data={"parser": "llamaparse"}),
        elements=elements,
    )

    chunks = chunk_document(doc, max_chunk_chars=400)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.char_count <= 450  # Allows line padding
        assert chunk.element_ids == ["doc-p1-e0"]
