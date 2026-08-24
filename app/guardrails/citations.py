"""Citation validation and claim grounding verification layer."""

import re
from typing import Any
from pydantic import BaseModel, Field

from app.config import get_logger
from app.generation import Citation
from app.guardrails.evidence import EvidenceBundle
from app.security.access import AccessScope

logger = get_logger(__name__)


class CitationValidationResult(BaseModel):
    """Structured audit of citations generated in an answer."""

    is_valid: bool
    total_citations: int = 0
    valid_citations: int = 0
    invalid_citations: list[str] = Field(default_factory=list)
    scope_violations: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    verified_citations: list[Citation] = Field(default_factory=list)
    reason: str | None = None


def validate_citations(
    answer: str,
    citations: list[Citation],
    evidence: EvidenceBundle,
    scope: AccessScope | None = None,
) -> CitationValidationResult:
    """Audit citations to ensure every citation strictly maps to retrieved evidence in active scope."""
    if not citations:
        # Check if answer claims insufficient evidence
        if "insufficient evidence" in answer.lower():
            return CitationValidationResult(
                is_valid=True,
                total_citations=0,
                valid_citations=0,
                verified_citations=[],
                reason="No citations required for insufficient evidence response.",
            )
        return CitationValidationResult(
            is_valid=False,
            total_citations=0,
            valid_citations=0,
            unsupported_claims=["Answer generated without any verifiable source citations."],
            reason="Zero citations found in generated answer.",
        )

    valid_cits: list[Citation] = []
    invalid_ids: list[str] = []
    scope_violations: list[str] = []
    unsupported: list[str] = []

    retrieved_chunk_ids = evidence.chunk_ids

    for cit in citations:
        cid = cit.chunk_id

        # 1. Ensure chunk was actually retrieved
        if cid not in retrieved_chunk_ids:
            logger.warning(f"Citation validation error: Chunk '{cid}' was not in retrieved evidence bundle.")
            invalid_ids.append(cid)
            continue

        chunk_item = evidence.get_chunk(cid)
        if not chunk_item:
            invalid_ids.append(cid)
            continue

        # 2. Scope check
        if scope and not scope.is_unrestricted():
            if scope.document_ids and chunk_item.document_id not in scope.document_ids:
                scope_violations.append(cid)
                continue
            if scope.vendor_ids and chunk_item.vendor and chunk_item.vendor.lower() not in [v.lower() for v in scope.vendor_ids]:
                scope_violations.append(cid)
                continue

        # 3. Content existence & minimal relevance verification
        if len(chunk_item.content.strip()) < 10:
            unsupported.append(f"Chunk '{cid}' has insufficient content.")
            continue

        valid_cits.append(
            Citation(
                chunk_id=chunk_item.chunk_id,
                vendor=chunk_item.vendor,
                document=chunk_item.document_id,
                page=chunk_item.page,
                section=chunk_item.section,
                snippet=cit.snippet or (chunk_item.content[:200] + "..."),
            )
        )

    is_all_valid = (len(invalid_ids) == 0) and (len(scope_violations) == 0) and (len(valid_cits) > 0)
    reason = None
    if not is_all_valid:
        reasons = []
        if invalid_ids:
            reasons.append(f"Invalid / hallucinated citations: {invalid_ids}")
        if scope_violations:
            reasons.append(f"Scope boundary violations: {scope_violations}")
        if not valid_cits:
            reasons.append("No valid citations remain after verification")
        reason = "; ".join(reasons)

    return CitationValidationResult(
        is_valid=is_all_valid,
        total_citations=len(citations),
        valid_citations=len(valid_cits),
        invalid_citations=invalid_ids,
        scope_violations=scope_violations,
        unsupported_claims=unsupported,
        verified_citations=valid_cits,
        reason=reason,
    )
