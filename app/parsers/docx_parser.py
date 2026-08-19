"""DOCX Document Parser using python-docx."""

from pathlib import Path
from typing import Any

import docx

from app.models import DocumentElement, ElementType
from app.parsers.base import BaseParser, CorruptFileError, ParserError


class DOCXParser(BaseParser):
    """Parser for Microsoft Word (.docx) documents."""

    def parse(self, file_path: Path, document_id: str) -> list[DocumentElement]:
        try:
            doc = docx.Document(str(file_path))
        except Exception as exc:
            raise CorruptFileError(f"Failed to open DOCX document '{file_path.name}': {exc}") from exc

        elements: list[DocumentElement] = []
        order = 0
        current_section = None

        for p in doc.paragraphs:
            text = p.text.strip()
            if not text:
                continue

            style_name = p.style.name.lower() if p.style and p.style.name else ""

            if "heading" in style_name:
                elem_type = ElementType.HEADING
                current_section = text
            elif "list" in style_name or text.startswith(("- ", "* ", "+ ")) or (text[0].isdigit() and ". " in text[:4]):
                elem_type = ElementType.LIST
            else:
                elem_type = ElementType.PARAGRAPH

            elements.append(
                DocumentElement(
                    element_id=f"{document_id}-e{order}",
                    document_id=document_id,
                    element_type=elem_type,
                    content=text,
                    order=order,
                    page_number=None,
                    section=current_section,
                    metadata={
                        "source_path": str(file_path),
                        "parser": "docx_parser",
                        "style": style_name,
                    },
                )
            )
            order += 1

        for t in doc.tables:
            table_rows: list[list[str]] = []
            for row in t.rows:
                row_cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(row_cells):
                    table_rows.append(row_cells)

            if not table_rows:
                continue

            # Convert table rows to Markdown table format
            col_count = max(len(r) for r in table_rows)
            padded_rows = [r + [""] * (col_count - len(r)) for r in table_rows]

            header = "| " + " | ".join(padded_rows[0]) + " |"
            separator = "| " + " | ".join(["---"] * col_count) + " |"
            data_rows = ["| " + " | ".join(r) + " |" for r in padded_rows[1:]]

            table_content = "\n".join([header, separator] + data_rows) if data_rows else header

            elements.append(
                DocumentElement(
                    element_id=f"{document_id}-e{order}",
                    document_id=document_id,
                    element_type=ElementType.TABLE,
                    content=table_content,
                    order=order,
                    page_number=None,
                    section=current_section,
                    metadata={
                        "source_path": str(file_path),
                        "parser": "docx_parser",
                        "rows_count": str(len(table_rows)),
                        "cols_count": str(col_count),
                    },
                )
            )
            order += 1

        return elements
