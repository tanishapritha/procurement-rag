"""Security and validation subsystem for Procurement Intelligence RAG."""

from app.security.access import AccessScope, apply_access_scope_to_filter, is_chunk_in_scope
from app.security.files import (
    ArchiveLimitsExceededError,
    FileSecurityError,
    FileSizeLimitExceededError,
    validate_archive_security_limits,
    validate_file_security_limits,
)
from app.security.input import (
    InputGuard,
    InputValidationResult,
    InputValidationStatus,
    validate_input_query,
)
from app.security.prompt_injection import (
    DocumentInjectionScanner,
    InjectionScanResult,
    InjectionStatus,
    scan_document_text,
)

__all__ = [
    "AccessScope",
    "apply_access_scope_to_filter",
    "is_chunk_in_scope",
    "FileSecurityError",
    "FileSizeLimitExceededError",
    "ArchiveLimitsExceededError",
    "validate_file_security_limits",
    "validate_archive_security_limits",
    "InputGuard",
    "InputValidationResult",
    "InputValidationStatus",
    "validate_input_query",
    "DocumentInjectionScanner",
    "InjectionScanResult",
    "InjectionStatus",
    "scan_document_text",
]
