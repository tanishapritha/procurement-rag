"""Simplified and extensible ingestion pipeline for Procurement RAG."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llama_parse import LlamaParse

from app.config import get_logger, get_settings
from app.models import Document, DocumentElement, DocumentMetadata, ElementType
from app.parsers.base import (
    ArchiveSecurityError,
    CorruptFileError,
    EmptyDocumentError,
    EmptyFileError as ParserEmptyFileError,
    InvalidEncodingError,
    MalformedFileError,
    ParserError,
    PasswordProtectedError,
    UnsupportedFormatError,
)
from app.parsers.router import get_default_router

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".xlsx",
    ".csv",
    ".jpg",
    ".jpeg",
    ".png",
    ".zip",
)


# Custom Exceptions
class FileValidationError(Exception):
    """Base exception for file validation errors."""


class MissingSourceFileError(FileValidationError):
    """Raised when file does not exist."""


class NotAFileError(FileValidationError):
    """Raised when path is not a regular file."""


class UnsupportedExtensionError(FileValidationError):
    """Raised when file extension is not supported."""


class EmptyFileError(FileValidationError):
    """Raised when file is 0 bytes."""


class UnreadableFileError(FileValidationError):
    """Raised when file cannot be opened."""


class ParseError(Exception):
    """Raised when document parsing fails."""


def validate_file(file_path: Path | str) -> Path:
    """Validate input file existence, type, extension, size, and readability."""
    path = Path(file_path)

    if not path.exists():
        raise MissingSourceFileError(f"File does not exist: {path}")

    if not path.is_file():
        raise NotAFileError(f"Path is not a regular file: {path}")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedExtensionError(
            f"Unsupported extension '{path.suffix}'. Supported extensions: {supported}"
        )

    if path.stat().st_size == 0:
        raise EmptyFileError(f"File is empty: {path}")

    from app.security.files import validate_file_security_limits
    validate_file_security_limits(path)

    try:
        with path.open("rb") as handle:
            handle.read(1)
    except OSError as exc:
        raise UnreadableFileError(f"File cannot be read: {path}") from exc

    return path.resolve()


def detect_format(file_path: Path) -> str:
    """Extract format identifier from file extension."""
    return file_path.suffix.lower().lstrip(".")


def _classify_markdown_element(text: str) -> ElementType:
    """Classify markdown block content into an ElementType (backward compatible)."""
    from app.parsers.pdf_parser import classify_markdown_element
    return classify_markdown_element(text)


def parse_with_llamaparse(file_path: Path) -> list[Any]:
    """Parse document using LlamaParse SDK (backward compatible)."""
    settings = get_settings()

    if not settings.is_llamaparse_configured:
        raise ParseError(
            "LLAMAPARSE_API_KEY is not configured in environment or .env file."
        )

    try:
        parser = LlamaParse(
            api_key=settings.llamaparse_api_key,
            result_type="markdown",
            verbose=False,
        )
        return parser.load_data(str(file_path))
    except Exception as exc:
        raise ParseError(f"LlamaParse failed on {file_path.name}: {exc}") from exc


def normalize_llamaparse_output(
    llama_docs: list[Any], document_id: str, source_path: Path
) -> list[DocumentElement]:
    """Convert LlamaParse output chunks/pages into canonical DocumentElements (backward compatible)."""
    elements: list[DocumentElement] = []
    order = 0

    for idx, doc in enumerate(llama_docs):
        page_num = idx + 1
        if hasattr(doc, "metadata") and isinstance(doc.metadata, dict):
            raw_page = doc.metadata.get("page_label") or doc.metadata.get("page")
            if raw_page and str(raw_page).isdigit():
                page_num = int(raw_page)

        text = getattr(doc, "text", str(doc)).strip()
        if not text:
            continue

        blocks = [b.strip() for b in text.split("\n\n") if b.strip()]

        for block in blocks:
            element_type = _classify_markdown_element(block)
            elements.append(
                DocumentElement(
                    element_id=f"{document_id}-p{page_num}-e{order}",
                    document_id=document_id,
                    element_type=element_type,
                    content=block,
                    order=order,
                    page_number=page_num,
                    metadata={
                        "source_path": str(source_path),
                        "parser": "llamaparse",
                    },
                )
            )
            order += 1

    return elements


def ingest_document(file_path: Path | str) -> Document:
    """Execute complete ingestion pipeline: validate -> detect -> route parse -> normalize -> Document."""
    validated_path = validate_file(file_path)
    file_type = detect_format(validated_path)
    document_id = validated_path.stem

    logger.info(f"Ingesting document '{validated_path.name}' (type: {file_type})...")

    try:
        router = get_default_router()
        elements = router.parse_file(validated_path, document_id)
    except (ParserError, ArchiveSecurityError, CorruptFileError, UnsupportedFormatError) as exc:
        raise ParseError(f"Parsing failed for '{validated_path.name}': {exc}") from exc
    except Exception as exc:
        raise ParseError(f"Unexpected error while parsing '{validated_path.name}': {exc}") from exc

    # Determine pages count if available
    pages = {e.page_number for e in elements if e.page_number is not None}
    page_count = str(len(pages)) if pages else "1"

    # Infer vendor name from filename heuristic or elements
    vendor = None
    name_lower = validated_path.stem.lower()
    if "_" in name_lower:
        vendor_candidate = name_lower.split("_")[0]
        if vendor_candidate not in ("procurement", "contract", "doc", "rfp", "tender"):
            vendor = vendor_candidate.title()

    metadata_dict = {
        "parser": elements[0].metadata.get("parser", "router") if elements else "router",
        "page_count": page_count,
        "element_count": str(len(elements)),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "source_format": file_type,
    }
    if vendor:
        metadata_dict["vendor"] = vendor

    metadata = DocumentMetadata(data=metadata_dict)

    doc = Document(
        document_id=document_id,
        filename=validated_path.name,
        file_type=file_type,
        source_path=validated_path,
        metadata=metadata,
        elements=elements,
    )
    logger.info(
        f"Successfully ingested '{validated_path.name}' ({len(elements)} elements, {page_count} pages)."
    )
    return doc


def ingest_and_chunk_document(file_path: Path | str):
    """Execute complete ingestion pipeline and chunk the canonical document."""
    from app.chunking import chunk_document

    doc = ingest_document(file_path)
    chunks = chunk_document(doc)
    return doc, chunks
