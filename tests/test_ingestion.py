"""Tests for the consolidated ingestion module and LlamaParse integration."""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.config import PROJECT_ROOT, Settings, get_settings
from app.ingestion import (
    EmptyFileError,
    MissingSourceFileError,
    NotAFileError,
    ParseError,
    UnreadableFileError,
    UnsupportedExtensionError,
    _classify_markdown_element,
    detect_format,
    ingest_document,
    normalize_llamaparse_output,
    validate_file,
)
from app.models import Document, ElementType


# --- File Validation Tests ---


def test_validate_file_success(tmp_path: Path):
    """Valid PDF file passes validation."""
    pdf = tmp_path / "valid.pdf"
    pdf.write_bytes(b"%PDF-1.4 header text")

    validated = validate_file(pdf)
    assert validated == pdf.resolve()


def test_validate_file_missing():
    """Missing file raises MissingSourceFileError."""
    with pytest.raises(MissingSourceFileError, match="File does not exist"):
        validate_file("data/raw/nonexistent.pdf")


def test_validate_file_directory(tmp_path: Path):
    """Directory path raises NotAFileError."""
    with pytest.raises(NotAFileError, match="not a regular file"):
        validate_file(tmp_path)


def test_validate_file_unsupported_extension(tmp_path: Path):
    """Unsupported extension raises UnsupportedExtensionError."""
    txt_file = tmp_path / "doc.txt"
    txt_file.write_text("hello", encoding="utf-8")

    with pytest.raises(UnsupportedExtensionError, match="Unsupported extension"):
        validate_file(txt_file)


def test_validate_file_empty(tmp_path: Path):
    """Zero-byte file raises EmptyFileError."""
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.touch()

    with pytest.raises(EmptyFileError, match="File is empty"):
        validate_file(empty_pdf)


def test_detect_format():
    """Format detection returns suffix without dot."""
    assert detect_format(Path("contract.pdf")) == "pdf"
    assert detect_format(Path("spec.DOCX")) == "docx"
    assert detect_format(Path("sheets.xlsx")) == "xlsx"


# --- Markdown Element Classification & Normalization Tests ---


def test_classify_markdown_element():
    """Test markdown content classification."""
    assert _classify_markdown_element("# Section Title") == ElementType.HEADING
    assert _classify_markdown_element("## Subsection") == ElementType.HEADING
    assert _classify_markdown_element("| H1 | H2 |\n|---|---|\n| V1 | V2 |") == ElementType.TABLE
    assert _classify_markdown_element("- Item 1\n- Item 2") == ElementType.LIST
    assert _classify_markdown_element("1. First item\n2. Second item") == ElementType.LIST
    assert _classify_markdown_element("Standard paragraph text.") == ElementType.PARAGRAPH
    assert _classify_markdown_element("   ") == ElementType.UNKNOWN


def test_normalize_llamaparse_output(tmp_path: Path):
    """Test converting LlamaParse doc objects into DocumentElements with metadata & order."""
    doc_path = tmp_path / "test.pdf"

    # Mock LlamaParse doc object
    mock_doc1 = MagicMock()
    mock_doc1.text = "# Heading Page 1\n\nParagraph text page 1."
    mock_doc1.metadata = {"page_label": "1"}

    mock_doc2 = MagicMock()
    mock_doc2.text = "| Col1 | Col2 |\n|---|---|\n| A | B |"
    mock_doc2.metadata = {"page_label": "2"}

    elements = normalize_llamaparse_output(
        [mock_doc1, mock_doc2], document_id="test", source_path=doc_path
    )

    assert len(elements) == 3
    assert elements[0].element_type == ElementType.HEADING
    assert elements[0].page_number == 1
    assert elements[0].order == 0

    assert elements[1].element_type == ElementType.PARAGRAPH
    assert elements[1].page_number == 1
    assert elements[1].order == 1

    assert elements[2].element_type == ElementType.TABLE
    assert elements[2].page_number == 2
    assert elements[2].order == 2

    assert elements[0].metadata["source_path"] == str(doc_path)
    assert elements[0].metadata["parser"] == "llamaparse"


# --- Configuration & Error Handling Tests ---


def test_llamaparse_key_unconfigured():
    """Attempting ingestion without API key raises ParseError."""
    settings = Settings(llamaparse_api_key="")
    assert settings.is_llamaparse_configured is False


def test_llamaparse_missing_api_key_raises_parse_error(tmp_path: Path):
    """ParseError raised if API key is empty."""
    pdf = tmp_path / "test.pdf"
    pdf.write_bytes(b"%PDF test content")

    with patch.dict(os.environ, {"LLAMAPARSE_API_KEY": ""}):
        get_settings.cache_clear()
        with pytest.raises(ParseError, match="LLAMAPARSE_API_KEY is not configured"):
            ingest_document(pdf)
        get_settings.cache_clear()


# --- Integration Tests with Real Procurement PDFs ---


def test_real_procurement_text_table_pdf_ingestion():
    """Integration test: Ingest real text + table procurement PDF."""
    pdf_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "text_table"
        / "procurement_text_table.pdf"
    )
    if not pdf_path.exists():
        pytest.skip(f"Test PDF not found at {pdf_path}")

    doc = ingest_document(pdf_path)

    assert isinstance(doc, Document)
    assert doc.document_id == "procurement_text_table"
    assert doc.file_type == "pdf"
    assert doc.metadata.data["parser"] in ("llamaparse", "llamaparse_pdf")
    assert int(doc.metadata.data["page_count"]) >= 1
    assert len(doc.elements) >= 1

    # Verify provenance and order on all elements
    for idx, elem in enumerate(doc.elements):
        assert elem.order == idx
        assert elem.page_number is not None and elem.page_number >= 1
        assert elem.metadata["parser"] in ("llamaparse", "llamaparse_pdf")
        assert elem.metadata["source_path"] == str(pdf_path.resolve())


def test_real_procurement_scanned_pdf_ingestion():
    """Integration test: Ingest real scanned procurement PDF."""
    pdf_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "scanned"
        / "procurement_scanned.pdf"
    )
    if not pdf_path.exists():
        pytest.skip(f"Test PDF not found at {pdf_path}")

    doc = ingest_document(pdf_path)

    assert isinstance(doc, Document)
    assert doc.document_id == "procurement_scanned"
    assert doc.file_type == "pdf"
    assert doc.metadata.data["parser"] in ("llamaparse", "llamaparse_pdf")
    assert int(doc.metadata.data["page_count"]) >= 1
    assert len(doc.elements) >= 1

    # Verify provenance and order on all elements
    for idx, elem in enumerate(doc.elements):
        assert elem.order == idx
        assert elem.page_number is not None and elem.page_number >= 1
        assert elem.metadata["parser"] in ("llamaparse", "llamaparse_pdf")
        assert elem.metadata["source_path"] == str(pdf_path.resolve())
