"""Parser Router: Registry and format-based routing for document parsers."""

from pathlib import Path
from typing import ClassVar

from app.models import DocumentElement
from app.parsers.base import BaseParser, UnsupportedFormatError
from app.parsers.csv_parser import CSVParser
from app.parsers.docx_parser import DOCXParser
from app.parsers.image_parser import ImageParser
from app.parsers.pdf_parser import PDFParser
from app.parsers.xlsx_parser import XLSXParser
from app.parsers.zip_parser import ZIPParser


class ParserRouter:
    """Dispatches file parsing to the appropriate BaseParser implementation."""

    SUPPORTED_EXTENSIONS: ClassVar[tuple[str, ...]] = (
        ".pdf",
        ".docx",
        ".xlsx",
        ".csv",
        ".jpg",
        ".jpeg",
        ".png",
        ".zip",
    )

    def __init__(self) -> None:
        self._parsers: dict[str, BaseParser] = {}
        self._register_default_parsers()

    def _register_default_parsers(self) -> None:
        pdf_parser = PDFParser()
        docx_parser = DOCXParser()
        xlsx_parser = XLSXParser()
        csv_parser = CSVParser()
        image_parser = ImageParser()
        zip_parser = ZIPParser(router=self)

        self._parsers[".pdf"] = pdf_parser
        self._parsers[".docx"] = docx_parser
        self._parsers[".xlsx"] = xlsx_parser
        self._parsers[".csv"] = csv_parser
        self._parsers[".jpg"] = image_parser
        self._parsers[".jpeg"] = image_parser
        self._parsers[".png"] = image_parser
        self._parsers[".zip"] = zip_parser

    def register(self, extension: str, parser: BaseParser) -> None:
        """Register a custom parser for a given file extension."""
        ext = extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        self._parsers[ext] = parser

    def is_supported(self, file_path: Path | str) -> bool:
        """Check if file extension has a registered parser."""
        ext = Path(file_path).suffix.lower()
        return ext in self._parsers

    def get_parser(self, file_path: Path | str) -> BaseParser:
        """Retrieve the registered parser for a given file."""
        ext = Path(file_path).suffix.lower()
        if ext not in self._parsers:
            supported = ", ".join(sorted(self._parsers.keys()))
            raise UnsupportedFormatError(
                f"Unsupported extension '{ext}'. Supported formats: {supported}"
            )
        return self._parsers[ext]

    def parse_file(self, file_path: Path, document_id: str) -> list[DocumentElement]:
        """Route file parsing to the appropriate parser."""
        parser = self.get_parser(file_path)
        return parser.parse(file_path, document_id)


_default_router: ParserRouter | None = None


def get_default_router() -> ParserRouter:
    """Return singleton ParserRouter instance."""
    global _default_router
    if _default_router is None:
        _default_router = ParserRouter()
    return _default_router
