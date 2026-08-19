"""Base parser interface and exceptions for multi-format document ingestion."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from app.models import DocumentElement, ElementType


class ParserError(Exception):
    """Base exception for parser errors."""


class UnsupportedFormatError(ParserError):
    """Raised when an unsupported file format is encountered."""


class CorruptFileError(ParserError):
    """Raised when a file cannot be parsed due to corruption."""


class InvalidEncodingError(ParserError):
    """Raised when text encoding cannot be decoded or is invalid."""


class PasswordProtectedError(ParserError):
    """Raised when a document is password protected or encrypted."""


class MalformedFileError(ParserError):
    """Raised when spreadsheet, table, or structured data format is malformed."""


class EmptyFileError(ParserError):
    """Raised when input file is 0 bytes or contains no parseable content."""


class EmptyDocumentError(EmptyFileError):
    """Raised when a parsed document produces zero content elements."""


class ArchiveSecurityError(ParserError):
    """Raised when an archive contains insecure entries (e.g. zip-slip path traversal)."""


class BaseParser(ABC):
    """Abstract interface for all document parsers."""

    @abstractmethod
    def parse(self, file_path: Path, document_id: str) -> list[DocumentElement]:
        """Parse file into a sequence of canonical DocumentElements.

        Args:
            file_path: Path to the target document on disk.
            document_id: Unique document identifier.

        Returns:
            List of structured canonical DocumentElements.
        """
        raise NotImplementedError
