"""Grounded answer generation with strict provenance and citation mapping."""

import os
import re
import time
from typing import Any

from pydantic import BaseModel, Field

from app.config import get_logger, get_settings
from app.reranking import RerankResult
from app.retrieval import RetrievalResult

logger = get_logger(__name__)


class Citation(BaseModel):
    """Specific citation mapping back to exact source chunk and page."""

    chunk_id: str
    vendor: str | None = None
    document: str
    page: int | None = None
    section: str | None = None
    snippet: str


class GroundedAnswer(BaseModel):
    """Grounded answer synthesized exclusively from retrieved procurement evidence."""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    confidence_status: str = "grounded"  # grounded | partially_grounded | insufficient_evidence
    warnings: list[str] = Field(default_factory=list)
    model_name: str = "extractive-synthesizer"
    latency_ms: float = 0.0


PROMPT_TEMPLATE = """You are a precision Procurement Intelligence Assistant.
Your task is to answer the user's procurement question EXCLUSIVELY using the verified evidence chunks provided below.

RULES:
1. Answer ONLY using the facts stated in the provided evidence chunks.
2. If the evidence is insufficient or does not mention the answer, explicitly state: "Based on the provided documents, there is insufficient evidence to answer this question."
3. NEVER fabricate dates, SLA percentages, prices, penalty terms, or contract numbers.
4. CITE the source chunk for every factual claim using [Chunk ID] (e.g. [procurement_text_table-chunk-0098]).
5. Preserve exact numbers, legal clauses, and milestone identifiers.

EVIDENCE CHUNKS:
{evidence_text}

USER QUESTION:
{question}

GROUNDED ANSWER (with citations):"""


def format_evidence_block(evidence: list[RetrievalResult] | list[RerankResult]) -> str:
    """Format candidate evidence chunks for LLM context."""
    blocks = []
    for item in evidence:
        res = item.result if isinstance(item, RerankResult) else item
        vendor_info = f" | Vendor: {res.vendor}" if res.vendor else ""
        section_info = f" | Section: {res.section}" if res.section else ""
        page_info = f" | Page: {res.start_page}" if res.start_page else ""

        block = f"--- CHUNK ID: {res.chunk_id}{vendor_info}{section_info}{page_info} ---\n{res.content.strip()}"
        blocks.append(block)
    return "\n\n".join(blocks)


class GroundedGenerator:
    """Generates cited procurement answers with strict hallucination controls."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("LLM_MODEL", "extractive-synthesizer")

    def _extract_citations(
        self,
        answer_text: str,
        evidence: list[RetrievalResult] | list[RerankResult],
    ) -> list[Citation]:
        """Extract [chunk_id] references from answer text and map to metadata."""
        chunk_map: dict[str, RetrievalResult] = {}
        for item in evidence:
            res = item.result if isinstance(item, RerankResult) else item
            chunk_map[res.chunk_id] = res

        # Find all citations in format [chunk_id]
        cited_ids = re.findall(r"\[([a-zA-Z0-9_\-]+)\]", answer_text)
        unique_cited = []
        for cid in cited_ids:
            if cid in chunk_map and cid not in unique_cited:
                unique_cited.append(cid)

        # If no explicit bracket citations generated, associate top relevant evidence
        if not unique_cited and evidence:
            first_item = evidence[0].result if isinstance(evidence[0], RerankResult) else evidence[0]
            unique_cited = [first_item.chunk_id]

        citations: list[Citation] = []
        for cid in unique_cited:
            res = chunk_map.get(cid)
            if res:
                snippet = res.content.strip()[:200] + "..." if len(res.content) > 200 else res.content.strip()
                citations.append(
                    Citation(
                        chunk_id=res.chunk_id,
                        vendor=res.vendor,
                        document=res.document_id,
                        page=res.start_page,
                        section=res.section,
                        snippet=snippet,
                    )
                )
        return citations

    def _synthesize_local(
        self,
        question: str,
        evidence: list[RetrievalResult] | list[RerankResult],
    ) -> tuple[str, str, list[str]]:
        """High-precision extractive grounded synthesizer for local offline execution."""
        if not evidence:
            return (
                "Based on the provided documents, there is insufficient evidence to answer this question.",
                "insufficient_evidence",
                ["No relevant chunks found in the vector index."],
            )

        q_tokens = set(re.findall(r"\b[a-zA-Z0-9]+\b", question.lower()))
        meaningful_q_tokens = {t for t in q_tokens if len(t) > 2 and t not in ("what", "when", "where", "which", "how", "the", "and", "for", "this", "that", "are")}

        # Check evidence relevance against query
        relevant_sentences: list[tuple[str, str, float]] = []
        for item in evidence:
            res = item.result if isinstance(item, RerankResult) else item
            score = item.rerank_score if isinstance(item, RerankResult) else res.score

            sentences = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", res.content) if len(s.strip()) > 15]
            for s in sentences:
                s_tokens = set(re.findall(r"\b[a-zA-Z0-9]+\b", s.lower()))
                matches = meaningful_q_tokens.intersection(s_tokens)
                if matches or score > 0.4:
                    overlap_ratio = len(matches) / max(len(meaningful_q_tokens), 1)
                    relevant_sentences.append((s, res.chunk_id, overlap_ratio + score))

        if not relevant_sentences:
            return (
                "Based on the provided documents, there is insufficient evidence to answer this question.",
                "insufficient_evidence",
                ["Retrieved chunks did not contain matching terms or evidence for this question."],
            )

        relevant_sentences.sort(key=lambda x: x[2], reverse=True)
        top_sentences = relevant_sentences[:4]

        # Assemble grounded response
        answer_parts = []
        for text_sent, chunk_id, _ in top_sentences:
            clean_sent = text_sent.replace("\n", " ").strip()
            answer_parts.append(f"{clean_sent} [{chunk_id}]")

        answer_text = "\n\n".join(answer_parts)
        return answer_text, "grounded", []

    def generate_answer(
        self,
        question: str,
        evidence: list[RetrievalResult] | list[RerankResult],
    ) -> GroundedAnswer:
        """Synthesize cited answer from evidence."""
        t0 = time.perf_counter()

        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key and openai_key.startswith("sk-"):
            try:
                import httpx
                evidence_text = format_evidence_block(evidence)
                prompt = PROMPT_TEMPLATE.format(evidence_text=evidence_text, question=question)

                response = httpx.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                    },
                    timeout=20.0,
                )
                if response.status_code == 200:
                    ans_text = response.json()["choices"][0]["message"]["content"].strip()
                    status = "insufficient_evidence" if "insufficient evidence" in ans_text.lower() else "grounded"
                    citations = self._extract_citations(ans_text, evidence)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                    return GroundedAnswer(
                        question=question,
                        answer=ans_text,
                        citations=citations,
                        evidence_chunk_ids=[c.chunk_id for c in citations],
                        confidence_status=status,
                        warnings=[] if status == "grounded" else ["Evidence was partial or insufficient."],
                        model_name="gpt-4o-mini",
                        latency_ms=elapsed_ms,
                    )
            except Exception as exc:
                logger.warning(f"OpenAI generation failed: {exc}. Falling back to local synthesizer.")

        # Local deterministic synthesizer fallback
        ans_text, status, warnings = self._synthesize_local(question, evidence)
        citations = self._extract_citations(ans_text, evidence)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return GroundedAnswer(
            question=question,
            answer=ans_text,
            citations=citations,
            evidence_chunk_ids=[c.chunk_id for c in citations],
            confidence_status=status,
            warnings=warnings,
            model_name="extractive-grounded-synthesizer",
            latency_ms=elapsed_ms,
        )


def generate_grounded_answer(
    question: str,
    evidence: list[RetrievalResult] | list[RerankResult],
    model_name: str | None = None,
) -> GroundedAnswer:
    """Convenience helper to generate grounded answer from evidence."""
    generator = GroundedGenerator(model_name=model_name)
    return generator.generate_answer(question=question, evidence=evidence)
