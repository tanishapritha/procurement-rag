"""Image Parser integrating OCR for JPG, JPEG, and PNG procurement documents."""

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
)
from app.parsers.pdf_parser import classify_markdown_element

logger = get_logger(__name__)

IMAGE_SIGNATURES = {
    b"\xff\xd8\xff": "jpeg",
    b"\x89PNG\r\n\x1a\n": "png",
}


def _verify_image_file(file_path: Path) -> None:
    """Verify that file has valid image magic bytes."""
    header = file_path.read_bytes()[:8]
    is_valid = any(header.startswith(sig) for sig in IMAGE_SIGNATURES)
    if not is_valid and len(header) < 4:
        raise CorruptFileError(f"Image file '{file_path.name}' is too small or corrupt.")


class ImageParser(BaseParser):
    """Parser for image formats (JPG, JPEG, PNG) using LlamaParse OCR."""

    def parse(self, file_path: Path, document_id: str) -> list[DocumentElement]:
        _verify_image_file(file_path)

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
            raise CorruptFileError(f"LlamaParse OCR failed on image '{file_path.name}': {exc}") from exc

        elements: list[DocumentElement] = []
        order = 0
        current_section = None
        source_format = file_path.suffix.lower().lstrip(".")

        for idx, doc in enumerate(raw_docs):
            page_num = idx + 1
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
                            "source_format": source_format,
                            "parser": "image_ocr_parser",
                        },
                    )
                )
                order += 1

        if not elements:
            raise EmptyDocumentError(f"Image '{file_path.name}' yielded no extractable text or content.")

        return elements
