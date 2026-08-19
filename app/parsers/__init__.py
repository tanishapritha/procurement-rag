"""Parsers package for multi-format document ingestion."""

from app.parsers.base import (
    ArchiveSecurityError,
    BaseParser,
    CorruptFileError,
    EmptyDocumentError,
    EmptyFileError,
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

__all__ = [
    "ArchiveSecurityError",
    "BaseParser",
    "CSVParser",
    "CorruptFileError",
    "DOCXParser",
    "EmptyDocumentError",
    "EmptyFileError",
    "ImageParser",
    "InvalidEncodingError",
    "MalformedFileError",
    "PDFParser",
    "ParserError",
    "ParserRouter",
    "PasswordProtectedError",
    "UnsupportedFormatError",
    "XLSXParser",
    "ZIPParser",
    "get_default_router",
]
