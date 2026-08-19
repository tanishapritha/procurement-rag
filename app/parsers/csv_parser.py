"""CSV Parser with multi-encoding and delimiter detection."""

import csv
import io
from pathlib import Path
from typing import Any

from app.models import DocumentElement, ElementType
from app.parsers.base import BaseParser, CorruptFileError, ParserError

ENCODINGS_TO_TRY = ("utf-8-sig", "utf-8", "latin-1", "cp1252", "iso-8859-1")


class CSVParser(BaseParser):
    """Parser for Comma-Separated Values (.csv) files."""

    def parse(self, file_path: Path, document_id: str) -> list[DocumentElement]:
        raw_bytes = file_path.read_bytes()
        text_content: str | None = None
        used_encoding: str = "utf-8"

        for enc in ENCODINGS_TO_TRY:
            try:
                text_content = raw_bytes.decode(enc)
                used_encoding = enc
                break
            except (UnicodeDecodeError, LookupError):
                continue

        if text_content is None:
            raise CorruptFileError(f"Unable to decode CSV '{file_path.name}' with supported encodings.")

        # Detect delimiter using Sniffer
        sample = text_content[:4096]
        try:
            sniffer = csv.Sniffer()
            dialect = sniffer.sniff(sample, delimiters=",\t;|")
            delimiter = dialect.delimiter
        except Exception:
            delimiter = ","

        reader = csv.reader(io.StringIO(text_content), delimiter=delimiter)
        rows: list[list[str]] = []
        for r in reader:
            cleaned_row = [col.strip().replace("\n", " ") for col in r]
            if any(cleaned_row):
                rows.append(cleaned_row)

        if not rows:
            return []

        col_count = max(len(r) for r in rows)
        padded_rows = [r + [""] * (col_count - len(r)) for r in rows]

        header = "| " + " | ".join(padded_rows[0]) + " |"
        separator = "| " + " | ".join(["---"] * col_count) + " |"
        data_rows = ["| " + " | ".join(r) + " |" for r in padded_rows[1:]]

        table_content = "\n".join([header, separator] + data_rows) if data_rows else header

        return [
            DocumentElement(
                element_id=f"{document_id}-e0",
                document_id=document_id,
                element_type=ElementType.TABLE,
                content=table_content,
                order=0,
                page_number=1,
                section="Data Table",
                metadata={
                    "source_path": str(file_path),
                    "parser": "csv_parser",
                    "encoding": used_encoding,
                    "delimiter": repr(delimiter),
                    "rows_count": str(len(rows)),
                    "cols_count": str(col_count),
                },
            )
        ]
