"""Document and archive security boundary with strict resource limits."""

import zipfile
from pathlib import Path
from typing import Any

from app.config import get_logger

logger = get_logger(__name__)

# Security threshold defaults
DEFAULT_MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024          # 20 MB
DEFAULT_MAX_ZIP_EXTRACT_SIZE_BYTES = 100 * 1024 * 1024   # 100 MB
DEFAULT_MAX_ARCHIVE_ENTRIES = 500
MAX_COMPRESSION_RATIO = 100.0  # Suspected zip bomb if uncompressed/compressed ratio exceeds this


class FileSecurityError(Exception):
    """Base exception for file security violations."""


class FileSizeLimitExceededError(FileSecurityError):
    """Raised when file size exceeds maximum permissible limit."""


class ArchiveLimitsExceededError(FileSecurityError):
    """Raised when ZIP archive exceeds size, entry count, or decompression ratio limits."""


class NestedArchiveError(FileSecurityError):
    """Raised when nested compressed archives are detected."""


def validate_file_security_limits(
    file_path: Path | str,
    max_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> Path:
    """Validate file existence and enforce maximum file size limits."""
    path = Path(file_path)
    if not path.exists():
        raise FileSecurityError(f"File not found: {path}")

    size = path.stat().st_size
    if size > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        actual_mb = size / (1024 * 1024)
        raise FileSizeLimitExceededError(
            f"File '{path.name}' size ({actual_mb:.2f} MB) exceeds maximum allowed limit of {max_mb:.2f} MB."
        )

    return path.resolve()


def validate_archive_security_limits(
    archive_path: Path | str,
    max_uncompressed_bytes: int = DEFAULT_MAX_ZIP_EXTRACT_SIZE_BYTES,
    max_entries: int = DEFAULT_MAX_ARCHIVE_ENTRIES,
    allow_nested_archives: bool = False,
) -> dict[str, Any]:
    """Inspect ZIP archive metadata to prevent ZIP bombs, nested archive attacks, and resource exhaustion."""
    path = Path(archive_path)
    validate_file_security_limits(path)

    if not zipfile.is_zipfile(path):
        raise FileSecurityError(f"File '{path.name}' is not a valid ZIP archive.")

    compressed_size = path.stat().st_size

    with zipfile.ZipFile(path, "r") as archive:
        entries = archive.infolist()

        if len(entries) > max_entries:
            raise ArchiveLimitsExceededError(
                f"Archive '{path.name}' contains {len(entries)} entries, exceeding the maximum allowed limit of {max_entries}."
            )

        total_uncompressed = 0
        for entry in entries:
            # Check for nested archives
            if not allow_nested_archives and entry.filename.lower().endswith((".zip", ".tar", ".gz", ".7z", ".rar")):
                raise NestedArchiveError(
                    f"Archive '{path.name}' contains forbidden nested archive entry: '{entry.filename}'."
                )

            total_uncompressed += entry.file_size
            if total_uncompressed > max_uncompressed_bytes:
                max_mb = max_uncompressed_bytes / (1024 * 1024)
                actual_mb = total_uncompressed / (1024 * 1024)
                raise ArchiveLimitsExceededError(
                    f"Archive '{path.name}' uncompressed size ({actual_mb:.2f} MB) exceeds limit of {max_mb:.2f} MB."
                )

        # Decompression bomb ratio check
        if compressed_size > 0:
            ratio = total_uncompressed / compressed_size
            if ratio > MAX_COMPRESSION_RATIO and total_uncompressed > (10 * 1024 * 1024):
                raise ArchiveLimitsExceededError(
                    f"Archive '{path.name}' exhibits suspicious compression ratio ({ratio:.1f}:1), potential decompression bomb."
                )

    return {
        "entry_count": len(entries),
        "compressed_bytes": compressed_size,
        "uncompressed_bytes": total_uncompressed,
        "is_safe": True,
    }
