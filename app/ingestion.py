"""Simplified ingestion pipeline for Procurement RAG using LlamaParse."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llama_parse import LlamaParse

from app.config import get_logger, get_settings
from app.models import Document, DocumentElement, DocumentMetadata, ElementType

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".xlsx")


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
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise UnsupportedExtensionError(
            f"Unsupported extension '{path.suffix}'. Supported extensions: {supported}"
        )

    if path.stat().st_size == 0:
        raise EmptyFileError(f"File is empty: {path}")

    try:
        with path.open("rb") as handle:
            handle.read(1)
    except OSError as exc:
        raise UnreadableFileError(f"File cannot be read: {path}") from exc

    return path.resolve()


def detect_format(file_path: Path) -> str:
    """Extract format identifier from file extension."""
    return file_path.suffix.lower().lstrip(".")


def parse_with_llamaparse(file_path: Path) -> list[Any]:
    """Parse document using LlamaParse SDK."""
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


def _classify_markdown_element(text: str) -> ElementType:
    """Classify markdown block content into an ElementType."""
    stripped = text.strip()
    if not stripped:
        return ElementType.UNKNOWN
    if stripped.startswith("#"):
        return ElementType.HEADING
    if "|" in stripped and "\n" in stripped and "-" in stripped:
        return ElementType.TABLE
    if stripped.startswith(("- ", "* ", "+ ")) or (
        stripped[0].isdigit() and ". " in stripped[:4]
    ):
        return ElementType.LIST
    return ElementType.PARAGRAPH


def normalize_llamaparse_output(
    llama_docs: list[Any], document_id: str, source_path: Path
) -> list[DocumentElement]:
    """Convert LlamaParse output chunks/pages into canonical DocumentElements."""
    elements: list[DocumentElement] = []
    order = 0

    for idx, doc in enumerate(llama_docs):
        # Extract page number if present in metadata or fall back to index + 1
        page_num = idx + 1
        if hasattr(doc, "metadata") and isinstance(doc.metadata, dict):
            raw_page = doc.metadata.get("page_label") or doc.metadata.get("page")
            if raw_page and str(raw_page).isdigit():
                page_num = int(raw_page)

        text = getattr(doc, "text", str(doc)).strip()
        if not text:
            continue

        # Split text by double line breaks to isolate Markdown blocks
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
    """Execute complete ingestion pipeline: validate -> detect -> parse -> normalize -> Document."""
    validated_path = validate_file(file_path)
    file_type = detect_format(validated_path)
    document_id = validated_path.stem

    logger.info(f"Ingesting document '{validated_path.name}' via LlamaParse...")
    raw_output = parse_with_llamaparse(validated_path)

    elements = normalize_llamaparse_output(
        raw_output, document_id=document_id, source_path=validated_path
    )

    metadata = DocumentMetadata(
        data={
            "parser": "llamaparse",
            "page_count": str(len(raw_output)),
            "element_count": str(len(elements)),
            "ingested_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    doc = Document(
        document_id=document_id,
        filename=validated_path.name,
        file_type=file_type,
        source_path=validated_path,
        metadata=metadata,
        elements=elements,
    )
    logger.info(
        f"Successfully ingested '{validated_path.name}' ({len(elements)} elements, {len(raw_output)} pages)."
    )
    return doc


def ingest_and_chunk_document(file_path: Path | str):
    """Execute complete ingestion pipeline and chunk the canonical document."""
    from app.chunking import chunk_document

    doc = ingest_document(file_path)
    chunks = chunk_document(doc)
    return doc, chunks

