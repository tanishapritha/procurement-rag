"""Unit tests for multi-format document parsers."""

import io
import tempfile
import zipfile
from pathlib import Path

import pytest

from app.models import ElementType
from app.parsers.base import ArchiveSecurityError, CorruptFileError, UnsupportedFormatError
from app.parsers.csv_parser import CSVParser
from app.parsers.docx_parser import DOCXParser
from app.parsers.router import ParserRouter, get_default_router
from app.parsers.xlsx_parser import XLSXParser
from app.parsers.zip_parser import ZIPParser


def test_parser_router_supported_formats():
    """Verify that parser router registers all supported extensions."""
    router = ParserRouter()
    assert router.is_supported("test.pdf")
    assert router.is_supported("test.docx")
    assert router.is_supported("test.xlsx")
    assert router.is_supported("test.csv")
    assert router.is_supported("test.jpg")
    assert router.is_supported("test.jpeg")
    assert router.is_supported("test.png")
    assert router.is_supported("test.zip")
    assert not router.is_supported("test.exe")

    with pytest.raises(UnsupportedFormatError):
        router.get_parser("test.mp4")


def test_csv_parser_semicolon_and_encoding():
    """Verify CSV parser correctly detects delimiter and converts rows into a table element."""
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as f:
        f.write("Item;Description;Price;Quantity\n")
        f.write("1;Laptop Computer;1200;5\n")
        f.write("2;Wireless Mouse;25;10\n")
        csv_path = Path(f.name)

    try:
        parser = CSVParser()
        elements = parser.parse(csv_path, "test_csv")
        assert len(elements) == 1
        elem = elements[0]
        assert elem.element_type == ElementType.TABLE
        assert "| Item | Description | Price | Quantity |" in elem.content
        assert "| 1 | Laptop Computer | 1200 | 5 |" in elem.content
        assert elem.metadata["rows_count"] == "3"
    finally:
        csv_path.unlink(missing_ok=True)


def test_zip_parser_security_zip_slip_rejection():
    """Verify ZIP parser catches and blocks malicious zip-slip path traversal archives."""
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as f:
        zip_path = Path(f.name)

    with zipfile.ZipFile(zip_path, "w") as zf:
        # Create an insecure relative path entry attempting to escape extraction root
        zf.writestr("../../etc/malicious.txt", "exploit payload")

    try:
        parser = ZIPParser()
        with pytest.raises(ArchiveSecurityError) as exc_info:
            parser.parse(zip_path, "test_zip")
        assert "Insecure ZIP entry detected" in str(exc_info.value) or "escapes extraction boundary" in str(exc_info.value)
    finally:
        zip_path.unlink(missing_ok=True)
