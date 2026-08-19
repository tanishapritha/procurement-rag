"""XLSX Spreadsheet Parser using openpyxl."""

from pathlib import Path
from typing import Any

import openpyxl

from app.models import DocumentElement, ElementType
from app.parsers.base import (
    BaseParser,
    CorruptFileError,
    EmptyDocumentError,
    MalformedFileError,
    ParserError,
    PasswordProtectedError,
)


class XLSXParser(BaseParser):
    """Parser for Microsoft Excel (.xlsx) spreadsheets."""

    def parse(self, file_path: Path, document_id: str) -> list[DocumentElement]:
        try:
            wb = openpyxl.load_workbook(str(file_path), data_only=True, read_only=True)
        except Exception as exc:
            err_msg = str(exc).lower()
            if "password" in err_msg or "encrypted" in err_msg:
                raise PasswordProtectedError(
                    f"XLSX spreadsheet '{file_path.name}' is password protected or encrypted: {exc}"
                ) from exc
            raise CorruptFileError(f"Failed to open XLSX spreadsheet '{file_path.name}': {exc}") from exc

        elements: list[DocumentElement] = []
        order = 0

        try:
            for sheet_idx, sheet_name in enumerate(wb.sheetnames):
                try:
                    sheet = wb[sheet_name]
                    sheet_rows: list[list[str]] = []

                    for row in sheet.iter_rows(values_only=True):
                        # Clean cell values
                        row_str = [str(cell).strip() if cell is not None else "" for cell in row]
                        if any(row_str):
                            sheet_rows.append(row_str)
                except Exception as exc:
                    raise MalformedFileError(
                        f"Malformed sheet '{sheet_name}' in '{file_path.name}': {exc}"
                    ) from exc

                if not sheet_rows:
                    continue

                # Add a heading for the Sheet
                elements.append(
                    DocumentElement(
                        element_id=f"{document_id}-s{sheet_idx}-e{order}",
                        document_id=document_id,
                        element_type=ElementType.HEADING,
                        content=f"# Sheet: {sheet_name}",
                        order=order,
                        page_number=sheet_idx + 1,
                        section=sheet_name,
                        metadata={
                            "source_path": str(file_path),
                            "source_format": "xlsx",
                            "parser": "xlsx_parser",
                            "sheet_name": sheet_name,
                        },
                    )
                )
                order += 1

                # Convert rows to Markdown table
                col_count = max(len(r) for r in sheet_rows)
                padded_rows = [r + [""] * (col_count - len(r)) for r in sheet_rows]

                header = "| " + " | ".join(padded_rows[0]) + " |"
                separator = "| " + " | ".join(["---"] * col_count) + " |"
                data_rows = ["| " + " | ".join(r) + " |" for r in padded_rows[1:]]

                table_content = "\n".join([header, separator] + data_rows) if data_rows else header

                elements.append(
                    DocumentElement(
                        element_id=f"{document_id}-s{sheet_idx}-e{order}",
                        document_id=document_id,
                        element_type=ElementType.TABLE,
                        content=table_content,
                        order=order,
                        page_number=sheet_idx + 1,
                        section=sheet_name,
                        metadata={
                            "source_path": str(file_path),
                            "source_format": "xlsx",
                            "parser": "xlsx_parser",
                            "sheet_name": sheet_name,
                            "rows_count": str(len(sheet_rows)),
                            "cols_count": str(col_count),
                        },
                    )
                )
                order += 1
        finally:
            wb.close()

        if not elements:
            raise EmptyDocumentError(f"XLSX spreadsheet '{file_path.name}' contains no readable rows.")

        return elements
