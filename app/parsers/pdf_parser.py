"""PDF Parser integrating LlamaParse for text, tables, and scanned OCR extraction."""

from pathlib import Path
from typing import Any

from llama_parse import LlamaParse

from app.config import get_logger, get_settings
from app.models import DocumentElement, ElementType
from app.parsers.base import (
    BaseParser,
    CorruptFileError,
    EmptyDocumentError,
    ParserError,
    PasswordProtectedError,
)

logger = get_logger(__name__)


def classify_markdown_element(text: str) -> ElementType:
    """Classify markdown block content into an ElementType."""
    stripped = text.strip()
    if not stripped:
        return ElementType.UNKNOWN
    if stripped.startswith("#"):
        return ElementType.HEADING
    if "|" in stripped and "\n" in stripped and "-" in stripped:
        return ElementType.TABLE
    if stripped.startswith(("- ", "* ", "+ ", "• ")) or (
        stripped[0].isdigit() and ". " in stripped[:4]
    ):
        return ElementType.LIST
    return ElementType.PARAGRAPH


class PDFParser(BaseParser):
    """Parser for PDF documents using LlamaParse."""

    def parse(self, file_path: Path, document_id: str) -> list[DocumentElement]:
        # Validate PDF header
        try:
            header = file_path.read_bytes()[:1024]
            if b"%PDF" not in header:
                raise CorruptFileError(f"File '{file_path.name}' is missing valid PDF header marker (%PDF).")
        except CorruptFileError:
            raise
        except Exception as exc:
            raise CorruptFileError(f"Failed to read PDF '{file_path.name}': {exc}") from exc

        settings = get_settings()
        if not settings.is_llamaparse_configured:
            raise ParserError("LLAMAPARSE_API_KEY is not configured in environment or .env file.")

        try:
            parser = LlamaParse(
                api_key=settings.llamaparse_api_key,
                result_type="markdown",
                verbose=False,
            )
            raw_docs = parser.load_data(str(file_path))
        except Exception as exc:
            err_msg = str(exc).lower()
            if "password" in err_msg or "encrypt" in err_msg:
                raise PasswordProtectedError(f"PDF '{file_path.name}' is password protected: {exc}") from exc
            raise CorruptFileError(f"LlamaParse failed on {file_path.name}: {exc}") from exc

        elements: list[DocumentElement] = []
        order = 0
        current_section = None

        for idx, doc in enumerate(raw_docs):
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
                elem_type = classify_markdown_element(block)
                if elem_type == ElementType.HEADING:
                    current_section = block.lstrip("#").strip()

                elements.append(
                    DocumentElement(
                        element_id=f"{document_id}-p{page_num}-e{order}",
                        document_id=document_id,
                        element_type=elem_type,
                        content=block,
                        order=order,
                        page_number=page_num,
                        section=current_section,
                        metadata={
                            "source_path": str(file_path),
                            "source_format": "pdf",
                            "parser": "llamaparse_pdf",
                        },
                    )
                )
                order += 1

        if not elements:
            raise EmptyDocumentError(f"PDF document '{file_path.name}' produced no extractable elements.")

        return elements
