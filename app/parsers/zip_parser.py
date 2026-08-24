"""ZIP Archive Parser with zip-slip protection and multi-file recursive routing."""

import os
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.models import DocumentElement, ElementType
from app.parsers.base import (
    ArchiveSecurityError,
    BaseParser,
    CorruptFileError,
    EmptyDocumentError,
    ParserError,
    PasswordProtectedError,
    UnsupportedFormatError,
)

if TYPE_CHECKING:
    from app.parsers.router import ParserRouter


def _is_safe_path(base_dir: Path, target_path: Path) -> bool:
    """Verify that target_path is strictly within base_dir (zip-slip protection)."""
    try:
        base_dir = base_dir.resolve()
        target_path = target_path.resolve()
        return target_path.is_relative_to(base_dir)
    except Exception:
        return False


class ZIPParser(BaseParser):
    """Parser for ZIP archive files."""

    def __init__(self, router: "ParserRouter | None" = None) -> None:
        self.router = router

    def parse(self, file_path: Path, document_id: str) -> list[DocumentElement]:
        if not zipfile.is_zipfile(file_path):
            raise CorruptFileError(f"'{file_path.name}' is not a valid ZIP archive.")

        from app.security.files import (
            ArchiveLimitsExceededError,
            NestedArchiveError,
            validate_archive_security_limits,
        )
        try:
            validate_archive_security_limits(file_path)
        except (ArchiveLimitsExceededError, NestedArchiveError) as exc:
            raise ArchiveSecurityError(f"Archive limits exceeded: {exc}") from exc

        # Import router lazily if not provided
        if self.router is None:
            from app.parsers.router import get_default_router
            self.router = get_default_router()

        elements: list[DocumentElement] = []
        order = 0

        with tempfile.TemporaryDirectory(prefix="procurement_zip_") as temp_dir:
            temp_dir_path = Path(temp_dir)

            try:
                with zipfile.ZipFile(file_path, "r") as archive:
                    # 1. Zip-slip security validation and password check
                    for member in archive.infolist():
                        if member.flag_bits & 0x1:
                            raise PasswordProtectedError(
                                f"ZIP archive '{file_path.name}' contains password-protected/encrypted entry: '{member.filename}'"
                            )

                        # Disallow absolute paths and traversal components
                        norm_name = member.filename.replace("\\", "/")
                        if norm_name.startswith("/") or ".." in norm_name.split("/"):
                            raise ArchiveSecurityError(
                                f"Insecure ZIP entry detected: '{member.filename}' (potential path traversal attack)."
                            )
                        target = temp_dir_path / member.filename
                        if not _is_safe_path(temp_dir_path, target):
                            raise ArchiveSecurityError(
                                f"Insecure extraction path: '{member.filename}' escapes extraction boundary."
                            )

                    # 2. Extract contents safely
                    archive.extractall(temp_dir_path)

            except (ArchiveSecurityError, PasswordProtectedError):
                raise
            except RuntimeError as exc:
                if "encrypted" in str(exc).lower() or "password" in str(exc).lower():
                    raise PasswordProtectedError(
                        f"ZIP archive '{file_path.name}' is password protected: {exc}"
                    ) from exc
                raise CorruptFileError(f"Failed to read ZIP archive '{file_path.name}': {exc}") from exc
            except Exception as exc:
                raise CorruptFileError(f"Failed to read ZIP archive '{file_path.name}': {exc}") from exc

            # 3. Traverse extracted files and route to parsers
            extracted_files = [p for p in temp_dir_path.rglob("*") if p.is_file() and not p.name.startswith(".")]

            if not extracted_files:
                raise EmptyDocumentError(f"ZIP archive '{file_path.name}' contains no files.")

            valid_processed_count = 0

            for child_file in sorted(extracted_files):
                rel_path = child_file.relative_to(temp_dir_path)
                child_ext = child_file.suffix.lower()

                # Check if format is supported
                if child_ext == ".zip" or not self.router.is_supported(child_file):
                    elements.append(
                        DocumentElement(
                            element_id=f"{document_id}-e{order}",
                            document_id=document_id,
                            element_type=ElementType.PARAGRAPH,
                            content=f"*Archive entry '{rel_path.as_posix()}' skipped (unsupported format '{child_ext}').*",
                            order=order,
                            section=f"Archive: {rel_path.as_posix()}",
                            metadata={
                                "source_path": str(file_path),
                                "source_format": "zip",
                                "archive_entry": rel_path.as_posix(),
                                "status": "skipped_unsupported_format",
                            },
                        )
                    )
                    order += 1
                    continue

                child_doc_id = f"{document_id}_{rel_path.stem}"

                # Add a heading element for the archive entry
                elements.append(
                    DocumentElement(
                        element_id=f"{document_id}-e{order}",
                        document_id=document_id,
                        element_type=ElementType.HEADING,
                        content=f"# Archive File: {rel_path.as_posix()}",
                        order=order,
                        section=f"Archive: {rel_path.as_posix()}",
                        metadata={
                            "source_path": str(file_path),
                            "source_format": "zip",
                            "archive_entry": rel_path.as_posix(),
                            "parser": "zip_parser",
                        },
                    )
                )
                order += 1

                try:
                    child_elements = self.router.parse_file(child_file, child_doc_id)
                    for ce in child_elements:
                        ce.order = order
                        ce.document_id = document_id
                        ce.metadata["archive_source"] = str(file_path)
                        ce.metadata["archive_entry"] = rel_path.as_posix()
                        elements.append(ce)
                        order += 1
                    valid_processed_count += 1
                except Exception as exc:
                    elements.append(
                        DocumentElement(
                            element_id=f"{document_id}-e{order}",
                            document_id=document_id,
                            element_type=ElementType.PARAGRAPH,
                            content=f"*Warning: Failed to parse archive entry '{rel_path.as_posix()}': {exc}*",
                            order=order,
                            section=f"Archive: {rel_path.as_posix()}",
                            metadata={
                                "source_path": str(file_path),
                                "source_format": "zip",
                                "archive_entry": rel_path.as_posix(),
                                "parser_error": str(exc),
                            },
                        )
                    )
                    order += 1

            if valid_processed_count == 0:
                raise EmptyDocumentError(
                    f"ZIP archive '{file_path.name}' contains no readable supported document files."
                )

        return elements
