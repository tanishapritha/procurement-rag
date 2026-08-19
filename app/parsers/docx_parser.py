"""DOCX Document Parser using python-docx."""

from pathlib import Path
from typing import Any

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.models import DocumentElement, ElementType
from app.parsers.base import (
    BaseParser,
    CorruptFileError,
    EmptyDocumentError,
    ParserError,
    PasswordProtectedError,
)


class DOCXParser(BaseParser):
    """Parser for Microsoft Word (.docx) documents."""

    def parse(self, file_path: Path, document_id: str) -> list[DocumentElement]:
        try:
            doc = docx.Document(str(file_path))
        except Exception as exc:
            err_msg = str(exc).lower()
            if "encrypted" in err_msg or "password" in err_msg:
                raise PasswordProtectedError(
                    f"DOCX document '{file_path.name}' is password protected or encrypted: {exc}"
                ) from exc
            raise CorruptFileError(f"Failed to open DOCX document '{file_path.name}': {exc}") from exc

        elements: list[DocumentElement] = []
        order = 0
        current_section = None
        page_approx = 1

        # Iterate over child elements of body to preserve true sequential document order
        body_children = list(doc._element.body) if hasattr(doc._element, "body") else []

        if not body_children:
            # Fallback to direct paragraphs / tables if body element is structured differently
            body_children = []

        for child in body_children:
            tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

            if tag == "p":
                p = Paragraph(child, doc)
                text = p.text.strip()
                if not text:
                    continue

                style_name = p.style.name.lower() if p.style and p.style.name else ""

                if "heading" in style_name or "title" in style_name:
                    elem_type = ElementType.HEADING
                    current_section = text
                elif (
                    "list" in style_name
                    or "bullet" in style_name
                    or text.startswith(("- ", "* ", "+ ", "• "))
                    or (text[0].isdigit() and ". " in text[:4])
                ):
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
                        page_number=page_approx,
                        section=current_section,
                        metadata={
                            "source_path": str(file_path),
                            "source_format": "docx",
                            "parser": "docx_parser",
                            "style": style_name,
                        },
                    )
                )
                order += 1

            elif tag == "tbl":
                t = Table(child, doc)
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
                        page_number=page_approx,
                        section=current_section,
                        metadata={
                            "source_path": str(file_path),
                            "source_format": "docx",
                            "parser": "docx_parser",
                            "rows_count": str(len(table_rows)),
                            "cols_count": str(col_count),
                        },
                    )
                )
                order += 1

        if not elements:
            raise EmptyDocumentError(f"DOCX document '{file_path.name}' contains no readable content.")

        return elements
