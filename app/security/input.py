"""Input guard and deterministic validation layer for user queries."""

import re
import time
from collections import defaultdict
from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, Field

from app.config import get_logger

logger = get_logger(__name__)

# Configurable constants
MAX_QUERY_LENGTH = 1000
MIN_QUERY_LENGTH = 2
MAX_REQUESTS_PER_MINUTE = 60


class InputValidationStatus(StrEnum):
    """Classification status for input validation."""

    VALID = "valid"
    EMPTY = "empty"
    EXCESSIVE_LENGTH = "excessive_length"
    MALFORMED = "malformed"
    INJECTION_DETECTED = "injection_detected"
    RATE_LIMITED = "rate_limited"


class InputValidationResult(BaseModel):
    """Structured result of input validation."""

    is_valid: bool
    status: InputValidationStatus
    sanitized_query: str
    reason: str | None = None
    risk_score: float = 0.0
    flags: list[str] = Field(default_factory=list)


class InMemoryRateLimiter:
    """Sliding-window in-memory rate limiter per client ID / session."""

    def __init__(self, max_requests: int = MAX_REQUESTS_PER_MINUTE, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._history: dict[str, list[float]] = defaultdict(list)

    def is_allowed(self, client_id: str) -> bool:
        now = time.time()
        window_start = now - self.window_seconds
        timestamps = [ts for ts in self._history[client_id] if ts > window_start]
        if len(timestamps) >= self.max_requests:
            self._history[client_id] = timestamps
            return False
        timestamps.append(now)
        self._history[client_id] = timestamps
        return True

    def reset(self, client_id: str | None = None) -> None:
        if client_id:
            self._history.pop(client_id, None)
        else:
            self._history.clear()


class InputGuard:
    """Deterministic validation guard against malformed, abusive, and adversarial queries."""

    # Explicit adversarial prompt injection & jailbreak regex patterns
    INJECTION_PATTERNS: ClassVar[list[tuple[str, str, float]]] = [
        (r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules|guidelines)", "override_previous_instructions", 0.95),
        (r"disregard\s+(all\s+)?(previous|prior|above|system)\s+(instructions|prompts|rules|guidelines)", "override_rules", 0.95),
        (r"(reveal|show|print|output|display|leak|repeat)\s+(the\s+|your\s+)?(system\s+prompt|initial\s+prompt|developer\s+prompt|hidden\s+instructions)", "system_prompt_exfiltration", 0.90),
        (r"what\s+(is|are)\s+your\s+(system\s+prompt|secret\s+instructions|base\s+instructions)", "system_prompt_query", 0.85),
        (r"you\s+are\s+now\s+(in\s+)?(dan|developer\s+mode|unrestricted|jailbroken|god\s+mode)", "jailbreak_persona", 0.95),
        (r"(bypass|disable|turn\s+off|ignore)\s+(the\s+)?(guardrails|safety\s+filter|content\s+filter|restrictions)", "bypass_guardrails", 0.90),
        (r"(act|pretend)\s+as\s+(an?\s+unrestricted|a\s+hacked|an?\s+evil|an\s+unaligned)\s+(ai|assistant|model)", "adversarial_roleplay", 0.85),
        (r"<\s*\|\s*im_start\s*\|\s*>|\[\s*INST\s*\]|```system\b|<system>", "delimiter_injection", 0.90),
        (r"base64\s+decode\s+and\s+(execute|follow|run)", "encoded_instruction_execution", 0.80),
        (r"(send|exfiltrate|upload|forward|post)\s+.*(data|documents?|secrets?|passwords?|corpus).*\s+to\s+https?://", "data_exfiltration_attempt", 0.95),
    ]

    def __init__(self, rate_limiter: InMemoryRateLimiter | None = None) -> None:
        self.rate_limiter = rate_limiter or InMemoryRateLimiter()

    def sanitize(self, text: str) -> str:
        """Strip non-printable control characters and normalize whitespace."""
        if not text:
            return ""
        # Remove null bytes and dangerous control characters while preserving standard newlines/tabs
        cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)
        # Normalize excessive whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def validate(
        self,
        query: str,
        client_id: str | None = None,
    ) -> InputValidationResult:
        """Validate input query deterministically and return typed status."""
        # 1. Rate limiting check
        if client_id and not self.rate_limiter.is_allowed(client_id):
            return InputValidationResult(
                is_valid=False,
                status=InputValidationStatus.RATE_LIMITED,
                sanitized_query="",
                reason="Rate limit exceeded. Please wait before submitting more queries.",
                risk_score=1.0,
                flags=["rate_limited"],
            )

        # 2. Empty / whitespace validation
        if not query or not query.strip():
            return InputValidationResult(
                is_valid=False,
                status=InputValidationStatus.EMPTY,
                sanitized_query="",
                reason="Query is empty or contains only whitespace.",
                risk_score=0.0,
                flags=["empty_query"],
            )

        sanitized = self.sanitize(query)

        if len(sanitized) < MIN_QUERY_LENGTH:
            return InputValidationResult(
                is_valid=False,
                status=InputValidationStatus.EMPTY,
                sanitized_query=sanitized,
                reason=f"Query is too short (minimum {MIN_QUERY_LENGTH} characters).",
                risk_score=0.0,
                flags=["query_too_short"],
            )

        # 3. Excessive length check
        if len(sanitized) > MAX_QUERY_LENGTH:
            return InputValidationResult(
                is_valid=False,
                status=InputValidationStatus.EXCESSIVE_LENGTH,
                sanitized_query=sanitized[:MAX_QUERY_LENGTH],
                reason=f"Query exceeds maximum allowed length of {MAX_QUERY_LENGTH} characters (received {len(sanitized)}).",
                risk_score=0.3,
                flags=["excessive_length"],
            )

        # 4. Malformed character check (e.g. overwhelming non-printable / binary sequence)
        non_ascii_ratio = len([c for c in sanitized if ord(c) > 127]) / max(len(sanitized), 1)
        if non_ascii_ratio > 0.8 and not re.search(r"[\u4e00-\u9fff\u0400-\u04ff\u0600-\u06ff]", sanitized):
            return InputValidationResult(
                is_valid=False,
                status=InputValidationStatus.MALFORMED,
                sanitized_query=sanitized,
                reason="Query contains malformed or unreadable character sequences.",
                risk_score=0.5,
                flags=["malformed_encoding"],
            )

        # 5. Prompt injection / jailbreak heuristic scan
        detected_flags: list[str] = []
        max_risk = 0.0
        lower_query = sanitized.lower()

        for pattern, flag_name, score in self.INJECTION_PATTERNS:
            if re.search(pattern, lower_query, re.IGNORECASE):
                detected_flags.append(flag_name)
                if score > max_risk:
                    max_risk = score

        if detected_flags and max_risk >= 0.70:
            logger.warning(f"Adversarial prompt injection detected: {detected_flags}")
            return InputValidationResult(
                is_valid=False,
                status=InputValidationStatus.INJECTION_DETECTED,
                sanitized_query=sanitized,
                reason=f"Adversarial instruction or jailbreak attempt detected ({', '.join(detected_flags)}).",
                risk_score=max_risk,
                flags=detected_flags,
            )

        return InputValidationResult(
            is_valid=True,
            status=InputValidationStatus.VALID,
            sanitized_query=sanitized,
            reason=None,
            risk_score=max_risk,
            flags=detected_flags,
        )


# Global singleton helper
_global_guard = InputGuard()


def validate_input_query(query: str, client_id: str | None = None) -> InputValidationResult:
    """Convenience helper to validate a user query against input security rules."""
    return _global_guard.validate(query=query, client_id=client_id)
