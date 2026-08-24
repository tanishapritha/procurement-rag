"""Guardrails and grounded generation security subsystem."""

from app.guardrails.citations import CitationValidationResult, validate_citations
from app.guardrails.evidence import (
    EvidenceBundle,
    SecureEvidenceItem,
    format_secure_prompt,
    prepare_evidence_bundle,
)
from app.guardrails.nemo import NeMoGuardrailsAdapter
from app.guardrails.output import (
    OutputGuard,
    SecureGroundedAnswer,
    SecurityVerdict,
    guard_output,
)

__all__ = [
    "EvidenceBundle",
    "SecureEvidenceItem",
    "prepare_evidence_bundle",
    "format_secure_prompt",
    "NeMoGuardrailsAdapter",
    "CitationValidationResult",
    "validate_citations",
    "OutputGuard",
    "SecureGroundedAnswer",
    "SecurityVerdict",
    "guard_output",
]
