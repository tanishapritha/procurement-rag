"""Tests for canonical document models."""

from pathlib import Path

from app.models import Document, DocumentElement, DocumentMetadata, ElementType


def test_element_type_enum_values():
    """Verify supported element types."""
    assert ElementType.HEADING == "heading"
    assert ElementType.PARAGRAPH == "paragraph"
    assert ElementType.LIST == "list"
    assert ElementType.TABLE == "table"
    assert ElementType.IMAGE == "image"
    assert ElementType.UNKNOWN == "unknown"


def test_document_element_instantiation():
    """Verify creation and fields of a DocumentElement."""
    element = DocumentElement(
        element_id="doc-1-p1-e0",
        document_id="doc-1",
        element_type=ElementType.PARAGRAPH,
        content="This is a test paragraph.",
        order=0,
        page_number=1,
        metadata={"parser": "llamaparse"},
    )

    assert element.element_id == "doc-1-p1-e0"
    assert element.document_id == "doc-1"
    assert element.element_type == ElementType.PARAGRAPH
    assert element.content == "This is a test paragraph."
    assert element.order == 0
    assert element.page_number == 1
    assert element.metadata["parser"] == "llamaparse"


def test_document_metadata_dict():
    """Verify DocumentMetadata dictionary storage."""
    meta = DocumentMetadata(data={"page_count": "10", "parser": "llamaparse"})
    assert meta.data["page_count"] == "10"
    assert meta.data["parser"] == "llamaparse"


def test_document_instantiation(tmp_path: Path):
    """Verify canonical Document creation with elements and metadata."""
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.touch()

    element = DocumentElement(
        element_id="sample-p1-e0",
        document_id="sample",
        element_type=ElementType.HEADING,
        content="# Section 1",
        order=0,
        page_number=1,
    )

    document = Document(
        document_id="sample",
        filename="sample.pdf",
        file_type="pdf",
        source_path=pdf_path,
        metadata=DocumentMetadata(data={"parser": "llamaparse"}),
        elements=[element],
    )

    assert document.document_id == "sample"
    assert document.filename == "sample.pdf"
    assert document.file_type == "pdf"
    assert document.source_path == pdf_path
    assert len(document.elements) == 1
    assert document.elements[0].content == "# Section 1"
