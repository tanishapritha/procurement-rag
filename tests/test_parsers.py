"""Comprehensive unit tests for multi-format document parsers and error handling."""

import io
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import docx
import openpyxl
import pytest

from app.models import ElementType
from app.parsers.base import (
    ArchiveSecurityError,
    CorruptFileError,
    EmptyDocumentError,
    InvalidEncodingError,
    MalformedFileError,
    ParserError,
    PasswordProtectedError,
    UnsupportedFormatError,
)
from app.parsers.csv_parser import CSVParser
from app.parsers.docx_parser import DOCXParser
from app.parsers.image_parser import ImageParser
from app.parsers.pdf_parser import PDFParser
from app.parsers.router import ParserRouter, get_default_router
from app.parsers.xlsx_parser import XLSXParser
from app.parsers.zip_parser import ZIPParser


# ── Parser Router Tests ───────────────────────────────────────────────────────

def test_parser_router_supported_formats():
    """Verify that parser router registers all supported extensions and rejects unsupported."""
    router = ParserRouter()
    assert router.is_supported("contract.pdf")
    assert router.is_supported("proposal.docx")
    assert router.is_supported("pricing.xlsx")
    assert router.is_supported("items.csv")
    assert router.is_supported("receipt.jpg")
    assert router.is_supported("scan.jpeg")
    assert router.is_supported("diagram.png")
    assert router.is_supported("bundle.zip")
    assert not router.is_supported("malicious.exe")
    assert not router.is_supported("audio.mp3")

    with pytest.raises(UnsupportedFormatError, match="Unsupported extension"):
        router.get_parser("video.mp4")


def test_parser_router_custom_registration():
    """Verify custom parser can be registered dynamically on router."""
    router = ParserRouter()

    class DummyParser(CSVParser):
        pass

    dummy = DummyParser()
    router.register(".custom", dummy)
    assert router.is_supported("test.custom")
    assert router.get_parser("test.custom") is dummy


# ── CSV Parser Tests ──────────────────────────────────────────────────────────

def test_csv_parser_normal_with_headers(tmp_path: Path):
    """Verify CSV parser correctly extracts standard comma-separated data."""
    csv_file = tmp_path / "procurement_items.csv"
    csv_file.write_text(
        "Vendor,Item,UnitPrice,Qty\nAcme Corp,Widget A,150.00,10\nBeta Ltd,Widget B,220.50,5\n",
        encoding="utf-8",
    )

    parser = CSVParser()
    elements = parser.parse(csv_file, "doc_csv")

    assert len(elements) == 1
    elem = elements[0]
    assert elem.element_type == ElementType.TABLE
    assert "| Vendor | Item | UnitPrice | Qty |" in elem.content
    assert "| Acme Corp | Widget A | 150.00 | 10 |" in elem.content
    assert "| Beta Ltd | Widget B | 220.50 | 5 |" in elem.content
    assert elem.metadata["rows_count"] == "3"
    assert elem.metadata["cols_count"] == "4"
    assert elem.metadata["source_format"] == "csv"


def test_csv_parser_semicolon_and_latin1_encoding(tmp_path: Path):
    """Verify CSV parser handles alternative delimiters and latin-1 encoding."""
    csv_file = tmp_path / "euro_procurement.csv"
    content = "Service;Montant;Statut\nConseil;5000;Valide\nMaintenance;1200;En cours\n"
    csv_file.write_bytes(content.encode("latin-1"))

    parser = CSVParser()
    elements = parser.parse(csv_file, "doc_euro")

    assert len(elements) == 1
    elem = elements[0]
    assert elem.element_type == ElementType.TABLE
    assert elem.metadata["delimiter"] == "';'"
    assert elem.metadata["rows_count"] == "3"


def test_csv_parser_empty_file(tmp_path: Path):
    """Verify empty CSV raises EmptyDocumentError."""
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text("", encoding="utf-8")

    parser = CSVParser()
    with pytest.raises(EmptyDocumentError, match="contains no readable rows"):
        parser.parse(csv_file, "doc_empty")


def test_csv_parser_corrupt_binary_null_bytes(tmp_path: Path):
    """Verify binary/corrupt file with null bytes raises CorruptFileError."""
    corrupt_file = tmp_path / "corrupt.csv"
    corrupt_file.write_bytes(b"\x00\x01\x02\x03\x04\x00corrupt")

    parser = CSVParser()
    with pytest.raises(CorruptFileError, match="contains null bytes"):
        parser.parse(corrupt_file, "doc_corrupt")


# ── DOCX Parser Tests ─────────────────────────────────────────────────────────

def test_docx_parser_headings_paragraphs_lists_tables(tmp_path: Path):
    """Verify DOCX parser parses headings, paragraphs, lists, and tables in document order."""
    docx_file = tmp_path / "sample_contract.docx"
    doc = docx.Document()

    # 1. Heading
    doc.add_heading("Master Services Agreement", level=1)

    # 2. Paragraph
    doc.add_paragraph("This Agreement is entered into by and between Buyer and Supplier.")

    # 3. Bullet list items
    doc.add_paragraph("- Compliance with ISO 27001", style="List Bullet")
    doc.add_paragraph("- Standard 30-day payment terms", style="List Bullet")

    # 4. Section Heading
    doc.add_heading("Pricing Schedule", level=2)

    # 5. Table
    table = doc.add_table(rows=2, cols=3)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Tier"
    hdr_cells[1].text = "Volume"
    hdr_cells[2].text = "Discount"
    row_cells = table.rows[1].cells
    row_cells[0].text = "Enterprise"
    row_cells[1].text = "1000+"
    row_cells[2].text = "15%"

    doc.save(str(docx_file))

    parser = DOCXParser()
    elements = parser.parse(docx_file, "doc_msa")

    assert len(elements) == 6

    # Heading 1
    assert elements[0].element_type == ElementType.HEADING
    assert elements[0].content == "Master Services Agreement"
    assert elements[0].order == 0

    # Paragraph
    assert elements[1].element_type == ElementType.PARAGRAPH
    assert "Agreement is entered into" in elements[1].content
    assert elements[1].section == "Master Services Agreement"
    assert elements[1].order == 1

    # Bullet lists
    assert elements[2].element_type == ElementType.LIST
    assert "ISO 27001" in elements[2].content
    assert elements[3].element_type == ElementType.LIST
    assert "30-day payment" in elements[3].content

    # Section Heading 2
    assert elements[4].element_type == ElementType.HEADING
    assert elements[4].content == "Pricing Schedule"

    # Table
    assert elements[5].element_type == ElementType.TABLE
    assert "| Tier | Volume | Discount |" in elements[5].content
    assert "| Enterprise | 1000+ | 15% |" in elements[5].content
    assert elements[5].metadata["rows_count"] == "2"
    assert elements[5].metadata["cols_count"] == "3"
    assert elements[5].section == "Pricing Schedule"


def test_docx_parser_empty_document(tmp_path: Path):
    """Verify DOCX with no text content raises EmptyDocumentError."""
    docx_file = tmp_path / "blank.docx"
    doc = docx.Document()
    doc.save(str(docx_file))

    parser = DOCXParser()
    with pytest.raises(EmptyDocumentError, match="contains no readable content"):
        parser.parse(docx_file, "doc_blank")


def test_docx_parser_corrupt_file(tmp_path: Path):
    """Verify corrupt DOCX file raises CorruptFileError."""
    corrupt_docx = tmp_path / "corrupt.docx"
    corrupt_docx.write_bytes(b"This is not a valid zip or docx archive.")

    parser = DOCXParser()
    with pytest.raises(CorruptFileError, match="Failed to open DOCX"):
        parser.parse(corrupt_docx, "doc_corrupt")


# ── XLSX Parser Tests ─────────────────────────────────────────────────────────

def test_xlsx_parser_multi_sheet(tmp_path: Path):
    """Verify XLSX parser extracts multiple sheets with headings, tables, and sheet provenance."""
    xlsx_file = tmp_path / "procurement_bid.xlsx"
    wb = openpyxl.Workbook()

    # Sheet 1: Vendor Details
    ws1 = wb.active
    ws1.title = "Vendor_Summary"
    ws1.append(["Field", "Value"])
    ws1.append(["Vendor Name", "Apex Logistics"])
    ws1.append(["Rating", "A+"])

    # Sheet 2: Rate Card
    ws2 = wb.create_sheet(title="Rate_Card")
    ws2.append(["Service", "Hourly Rate", "Currency"])
    ws2.append(["Consulting", "150", "USD"])
    ws2.append(["Deployment", "120", "USD"])

    wb.save(str(xlsx_file))
    wb.close()

    parser = XLSXParser()
    elements = parser.parse(xlsx_file, "doc_bid")

    assert len(elements) == 4

    # Sheet 1 Heading + Table
    assert elements[0].element_type == ElementType.HEADING
    assert elements[0].content == "# Sheet: Vendor_Summary"
    assert elements[0].metadata["sheet_name"] == "Vendor_Summary"
    assert elements[0].page_number == 1

    assert elements[1].element_type == ElementType.TABLE
    assert "| Field | Value |" in elements[1].content
    assert "| Vendor Name | Apex Logistics |" in elements[1].content
    assert elements[1].metadata["sheet_name"] == "Vendor_Summary"
    assert elements[1].metadata["rows_count"] == "3"

    # Sheet 2 Heading + Table
    assert elements[2].element_type == ElementType.HEADING
    assert elements[2].content == "# Sheet: Rate_Card"
    assert elements[2].metadata["sheet_name"] == "Rate_Card"
    assert elements[2].page_number == 2

    assert elements[3].element_type == ElementType.TABLE
    assert "| Service | Hourly Rate | Currency |" in elements[3].content
    assert "| Consulting | 150 | USD |" in elements[3].content
    assert elements[3].metadata["sheet_name"] == "Rate_Card"


def test_xlsx_parser_empty_workbook(tmp_path: Path):
    """Verify empty XLSX workbook raises EmptyDocumentError."""
    xlsx_file = tmp_path / "empty.xlsx"
    wb = openpyxl.Workbook()
    wb.save(str(xlsx_file))
    wb.close()

    parser = XLSXParser()
    with pytest.raises(EmptyDocumentError, match="contains no readable rows"):
        parser.parse(xlsx_file, "doc_empty")


def test_xlsx_parser_corrupt_file(tmp_path: Path):
    """Verify non-openpyxl corrupt file raises CorruptFileError."""
    corrupt_xlsx = tmp_path / "corrupt.xlsx"
    corrupt_xlsx.write_bytes(b"garbage not an xlsx zip")

    parser = XLSXParser()
    with pytest.raises(CorruptFileError, match="Failed to open XLSX"):
        parser.parse(corrupt_xlsx, "doc_corrupt")


# ── Image Parser Tests (OCR via LlamaParse) ───────────────────────────────────

def test_image_parser_with_mocked_llamaparse(tmp_path: Path):
    """Verify image parser processes JPG/PNG through OCR and categorizes markdown blocks."""
    img_file = tmp_path / "invoice.png"
    # Write valid PNG header (8 bytes) + dummy bytes
    img_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRdummydata")

    mock_doc = MagicMock()
    mock_doc.text = "# Invoice #INV-2026-001\n\nTotal Due: $4,500.00\n\n| Item | Cost |\n|---|---|\n| Support | $4500 |"

    parser = ImageParser()
    with patch("app.parsers.image_parser.get_settings") as mock_settings, \
         patch("app.parsers.image_parser.LlamaParse") as mock_lp_class:

        settings_instance = MagicMock()
        settings_instance.is_llamaparse_configured = True
        settings_instance.llamaparse_api_key = "mock_key"
        mock_settings.return_value = settings_instance

        mock_lp_instance = MagicMock()
        mock_lp_instance.load_data.return_value = [mock_doc]
        mock_lp_class.return_value = mock_lp_instance

        elements = parser.parse(img_file, "doc_img")

        assert len(elements) == 3
        assert elements[0].element_type == ElementType.HEADING
        assert "INV-2026-001" in elements[0].content
        assert elements[1].element_type == ElementType.PARAGRAPH
        assert "$4,500.00" in elements[1].content
        assert elements[2].element_type == ElementType.TABLE
        assert "| Support | $4500 |" in elements[2].content
        assert elements[0].metadata["source_format"] == "png"
        assert elements[0].metadata["parser"] == "image_ocr_parser"


def test_image_parser_corrupt_too_small(tmp_path: Path):
    """Verify truncated image file raises CorruptFileError."""
    corrupt_img = tmp_path / "corrupt.jpg"
    corrupt_img.write_bytes(b"xy")

    parser = ImageParser()
    with pytest.raises(CorruptFileError, match="too small or corrupt"):
        parser.parse(corrupt_img, "doc_corrupt_img")


# ── ZIP Parser Tests ──────────────────────────────────────────────────────────

def test_zip_parser_multiple_supported_files(tmp_path: Path):
    """Verify ZIP parser safely extracts and processes multiple supported files with archive provenance."""
    zip_file = tmp_path / "procurement_package.zip"

    with zipfile.ZipFile(zip_file, "w") as zf:
        zf.writestr("items.csv", "SKU,Qty\nA100,50\nB200,100\n")
        zf.writestr("notes.csv", "Note,Date\nReviewed,2026-08-19\n")

    parser = ZIPParser()
    elements = parser.parse(zip_file, "doc_pkg")

    assert len(elements) == 4

    # items.csv heading + table
    assert elements[0].element_type == ElementType.HEADING
    assert "items.csv" in elements[0].content
    assert elements[0].metadata["archive_entry"] == "items.csv"

    assert elements[1].element_type == ElementType.TABLE
    assert "| SKU | Qty |" in elements[1].content
    assert elements[1].metadata["archive_source"] == str(zip_file)
    assert elements[1].metadata["archive_entry"] == "items.csv"

    # notes.csv heading + table
    assert elements[2].element_type == ElementType.HEADING
    assert "notes.csv" in elements[2].content

    assert elements[3].element_type == ElementType.TABLE
    assert "| Note | Date |" in elements[3].content


def test_zip_parser_unsupported_files_skipped(tmp_path: Path):
    """Verify ZIP parser skips unsupported files with warning element and processes supported ones."""
    zip_file = tmp_path / "mixed_package.zip"

    with zipfile.ZipFile(zip_file, "w") as zf:
        zf.writestr("valid_data.csv", "Name,Amount\nAlpha,1000\n")
        zf.writestr("executable.bin", b"\x7fELFbinaryjunk")

    parser = ZIPParser()
    elements = parser.parse(zip_file, "doc_mixed")

    # Should contain skipped note for executable.bin, plus heading + table for valid_data.csv
    skipped_entries = [e for e in elements if "skipped (unsupported format" in e.content]
    table_entries = [e for e in elements if e.element_type == ElementType.TABLE]

    assert len(skipped_entries) == 1
    assert len(table_entries) == 1
    assert "| Alpha | 1000 |" in table_entries[0].content


def test_zip_parser_only_unsupported_files_raises_empty(tmp_path: Path):
    """Verify ZIP containing only unsupported files raises EmptyDocumentError."""
    zip_file = tmp_path / "unsupported_only.zip"

    with zipfile.ZipFile(zip_file, "w") as zf:
        zf.writestr("program.exe", "fake exe binary")

    parser = ZIPParser()
    with pytest.raises(EmptyDocumentError, match="contains no readable supported document files"):
        parser.parse(zip_file, "doc_unsupported")


def test_zip_parser_zip_slip_path_traversal_attack_blocked(tmp_path: Path):
    """Verify ZIP parser catches and blocks malicious zip-slip path traversal archives."""
    zip_file = tmp_path / "malicious_slip.zip"

    with zipfile.ZipFile(zip_file, "w") as zf:
        zf.writestr("../../escape_root.txt", "malicious payload")

    parser = ZIPParser()
    with pytest.raises(ArchiveSecurityError, match="potential path traversal attack|escapes extraction boundary"):
        parser.parse(zip_file, "doc_malicious")


def test_zip_parser_corrupt_archive(tmp_path: Path):
    """Verify non-zip file raises CorruptFileError."""
    corrupt_zip = tmp_path / "corrupt.zip"
    corrupt_zip.write_bytes(b"not a valid zip file")

    parser = ZIPParser()
    with pytest.raises(CorruptFileError, match="is not a valid ZIP archive"):
        parser.parse(corrupt_zip, "doc_corrupt_zip")
