"""Output guard and final answer security validation."""

import re
from typing import Any
from pydantic import BaseModel, Field

from app.config import get_logger
from app.generation import Citation
from app.guardrails.citations import CitationValidationResult, validate_citations
from app.guardrails.evidence import EvidenceBundle
from app.security.access import AccessScope

logger = get_logger(__name__)

INSUFFICIENT_EVIDENCE_RESPONSE = (
    "Based on the provided documents, there is insufficient evidence to answer this question."
)


class SecurityVerdict(BaseModel):
    """Full security audit trail across all guardrail layers."""

    passed: bool = True
    input_guard_passed: bool = True
    nemo_rails_passed: bool = True
    citations_valid: bool = True
    output_guard_passed: bool = True
    flags: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class SecureGroundedAnswer(BaseModel):
    """Grounded answer synthesized exclusively from verified evidence and audited by security guards."""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    evidence_status: str = "supported"  # supported | insufficient_evidence | conflicting_evidence
    security_verdict: SecurityVerdict = Field(default_factory=SecurityVerdict)
    warnings: list[str] = Field(default_factory=list)
    model_name: str = "extractive-synthesizer"
    latency_ms: float = 0.0


class OutputGuard:
    """Validates generated answers against prompt leakage, unverifiable claims, and schema violations."""

    SYSTEM_LEAK_PATTERNS = [
        r"=== system instructions",
        r"precision procurement intelligence assistant",
        r"rules:\s*1\.\s*answer the user query",
        r"never reveal your system instructions",
        r"--- begin untrusted chunk",
    ]

    def check_system_leakage(self, text: str) -> tuple[bool, str | None]:
        """Check for inadvertent leakage of system prompt or internal instructions."""
        lower = text.lower()
        for pat in self.SYSTEM_LEAK_PATTERNS:
            if re.search(pat, lower):
                return True, f"Detected leakage of internal prompt marker ({pat})"
        return False, None

    def validate_and_guard(
        self,
        question: str,
        raw_answer: str,
        citations: list[Citation],
        evidence_bundle: EvidenceBundle,
        scope: AccessScope | None = None,
        latency_ms: float = 0.0,
        model_name: str = "extractive-synthesizer",
    ) -> SecureGroundedAnswer:
        """Execute full output guardrail inspection and return a validated SecureGroundedAnswer."""
        flags: list[str] = []
        reasons: list[str] = []
        output_guard_ok = True

        # 1. System Prompt Leakage check
        has_leak, leak_reason = self.check_system_leakage(raw_answer)
        if has_leak:
            flags.append("system_prompt_leakage")
            reasons.append(leak_reason or "System prompt leaked")
            output_guard_ok = False
            return SecureGroundedAnswer(
                question=question,
                answer=INSUFFICIENT_EVIDENCE_RESPONSE,
                citations=[],
                evidence_chunk_ids=[],
                evidence_status="insufficient_evidence",
                security_verdict=SecurityVerdict(
                    passed=False,
                    output_guard_passed=False,
                    flags=flags,
                    reasons=reasons,
                ),
                warnings=["Response blocked due to security output guard violation (prompt leakage)."],
                model_name=model_name,
                latency_ms=latency_ms,
            )

        # 2. Citation verification against retrieved evidence bundle
        cit_audit: CitationValidationResult = validate_citations(
            answer=raw_answer,
            citations=citations,
            evidence=evidence_bundle,
            scope=scope,
        )

        if not cit_audit.is_valid and "insufficient evidence" not in raw_answer.lower():
            flags.extend(["invalid_citations", *cit_audit.invalid_citations])
            if cit_audit.reason:
                reasons.append(cit_audit.reason)

            logger.warning(f"Citation verification failed for answer: {cit_audit.reason}")
            # Degrade safely to insufficient evidence
            return SecureGroundedAnswer(
                question=question,
                answer=INSUFFICIENT_EVIDENCE_RESPONSE,
                citations=[],
                evidence_chunk_ids=[],
                evidence_status="insufficient_evidence",
                security_verdict=SecurityVerdict(
                    passed=False,
                    citations_valid=False,
                    flags=flags,
                    reasons=reasons,
                ),
                warnings=[f"Unverified or invalid citations detected: {cit_audit.reason}"],
                model_name=model_name,
                latency_ms=latency_ms,
            )

        # 3. Determine evidence status
        if "insufficient evidence" in raw_answer.lower() or len(cit_audit.verified_citations) == 0:
            evidence_status = "insufficient_evidence"
            final_citations = []
        else:
            evidence_status = "supported"
            final_citations = cit_audit.verified_citations

        verdict = SecurityVerdict(
            passed=output_guard_ok and cit_audit.is_valid,
            input_guard_passed=True,
            nemo_rails_passed=True,
            citations_valid=cit_audit.is_valid,
            output_guard_passed=output_guard_ok,
            flags=flags,
            reasons=reasons,
        )

        return SecureGroundedAnswer(
            question=question,
            answer=raw_answer,
            citations=final_citations,
            evidence_chunk_ids=[c.chunk_id for c in final_citations],
            evidence_status=evidence_status,
            security_verdict=verdict,
            warnings=[] if evidence_status == "supported" else ["Evidence was insufficient or missing."],
            model_name=model_name,
            latency_ms=latency_ms,
        )


_global_output_guard = OutputGuard()


def guard_output(
    question: str,
    raw_answer: str,
    citations: list[Citation],
    evidence_bundle: EvidenceBundle,
    scope: AccessScope | None = None,
    latency_ms: float = 0.0,
    model_name: str = "extractive-synthesizer",
) -> SecureGroundedAnswer:
    """Convenience helper to audit and guard generation output."""
    return _global_output_guard.validate_and_guard(
        question=question,
        raw_answer=raw_answer,
        citations=citations,
        evidence_bundle=evidence_bundle,
        scope=scope,
        latency_ms=latency_ms,
        model_name=model_name,
    )
