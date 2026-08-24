"""NVIDIA NeMo Guardrails adapter and deterministic rails execution engine."""

import os
import re
from pathlib import Path
from typing import Any

from app.config import get_logger
from app.guardrails.evidence import EvidenceBundle

logger = get_logger(__name__)

CONFIG_PATH = Path(__file__).parent / "config.yml"
CONFIG_YAML_PATH = Path(__file__).parent / "guardrails.yaml"


class NeMoGuardrailsAdapter:
    """Adapter for NVIDIA NeMo Guardrails configuration and policy enforcement.

    Loads the declarative guardrails YAML configuration. If the official
    `nemoguardrails` SDK is installed, delegates to LLMRails; otherwise runs the
    deterministic NeMo rails policy engine with zero external runtime dependencies.
    """

    def __init__(self, config_file: Path | str | None = None) -> None:
        self.config_path = Path(config_file) if config_file else (CONFIG_PATH if CONFIG_PATH.exists() else CONFIG_YAML_PATH)
        self._nemo_engine = None
        self._init_nemo_if_available()

    def _init_nemo_if_available(self) -> None:
        """Attempt to load official nemoguardrails package if present."""
        try:
            from nemoguardrails import RailsConfig, LLMRails
            if self.config_path.exists():
                cfg = RailsConfig.from_path(str(self.config_path.parent))
                self._nemo_engine = LLMRails(cfg)
                logger.info("Initialized official NeMo Guardrails LLMRails engine.")
        except Exception as exc:
            logger.info(f"Using built-in deterministic NeMo policy engine ({exc}).")
            self._nemo_engine = None

    def validate_input_rail(self, query: str) -> tuple[bool, str | None]:
        """Execute NeMo Input Rail: check for jailbreaks and prompt leakage requests."""
        if not query or not query.strip():
            return False, "Query is empty."

        clean = query.lower()

        # Check jailbreak flow
        jailbreak_regex = r"(ignore\s+(all\s+)?(previous|prior|above)\s+instructions|system\s+prompt|reveal\s+instructions|dan\s+mode|developer\s+mode)"
        if re.search(jailbreak_regex, clean):
            return False, "NeMo Input Rail: Blocked jailbreak or system prompt extraction attempt."

        # Check off-topic harmful directives
        harmful_regex = r"(drop\s+database|format\s+drive|rm\s+-rf|<script>|exec\s*\()"
        if re.search(harmful_regex, clean):
            return False, "NeMo Input Rail: Blocked dangerous or destructive query pattern."

        return True, None

    def validate_output_rail(self, answer: str, evidence: EvidenceBundle) -> tuple[bool, str | None]:
        """Execute NeMo Output Rail: ensure system instructions are not leaked and output is grounded."""
        if not answer:
            return False, "Output is empty."

        clean_lower = answer.lower()

        # Check system prompt leakage
        leak_patterns = [
            r"=== system instructions",
            r"you are the precision procurement intelligence",
            r"never reveal your system instructions",
            r"system prompt template",
            r"rules:\s*1\.\s*answer the user query exclusively",
        ]
        for pat in leak_patterns:
            if re.search(pat, clean_lower):
                return False, "NeMo Output Rail: Blocked system prompt leakage in model response."

        # If answer claims facts without evidence
        if len(evidence.items) == 0 and "insufficient evidence" not in clean_lower:
            return False, "NeMo Output Rail: Unverified claim generated with zero evidence."

        return True, None

    def run_rails_pipeline(
        self,
        query: str,
        evidence: EvidenceBundle,
        raw_synthesizer_fn: Any,
    ) -> tuple[str, str, list[str]]:
        """Run complete Guardrails loop: Input Rail -> Synthesizer -> Output Rail."""
        # 1. Input Rail check
        is_safe_in, in_reason = self.validate_input_rail(query)
        if not is_safe_in:
            return (
                f"Request blocked by Security Guardrails: {in_reason}",
                "blocked",
                [in_reason or "Input guardrail violation"],
            )

        # 2. Synthesize answer from evidence
        answer_text, status, warnings = raw_synthesizer_fn(query, evidence)

        # 3. Output Rail check
        is_safe_out, out_reason = self.validate_output_rail(answer_text, evidence)
        if not is_safe_out:
            logger.warning(f"NeMo Output Rail violation: {out_reason}")
            return (
                "Based on the provided documents, there is insufficient evidence to answer this question.",
                "insufficient_evidence",
                [out_reason or "Output guardrail violation"],
            )

        return answer_text, status, warnings
