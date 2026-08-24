"""Langfuse Observability & RAG Execution Tracing Subsystem.

Uses Langfuse SDK v4 API (start_observation / start_as_current_observation).
Falls back to local in-memory tracing when Langfuse is unavailable or disabled.
"""

from __future__ import annotations

import os
import time
import uuid
from collections import deque
from contextlib import contextmanager
from typing import Any

from pydantic import BaseModel, Field

from app.config import get_logger

logger = get_logger(__name__)

# Constants
DEFAULT_LANGFUSE_BASE_URL = "https://cloud.langfuse.com"
PROJECT_NAME = "Procurement Intelligence"
PIPELINE_VERSION = "2.0.0-security-obs"
PROMPT_VERSION = "v2-grounded-citation"


class SpanRecord(BaseModel):
    """Structured record of a single RAG pipeline stage observation."""

    name: str
    start_time: float
    end_time: float | None = None
    latency_ms: float = 0.0
    status: str = "success"  # success | error | blocked | warning
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class RAGTrace(BaseModel):
    """End-to-end trace representation for a single RAG question execution."""

    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str
    timestamp: float = Field(default_factory=time.time)
    status: str = "in_progress"  # in_progress | success | blocked | insufficient_evidence | error
    total_latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    spans: dict[str, SpanRecord] = Field(default_factory=dict)
    final_answer: str | None = None
    langfuse_url: str | None = None

    model_config = {"arbitrary_types_allowed": True}

    # Internal handle to Langfuse SDK client (if enabled)
    _lf_client: Any = None
    # Langfuse trace context for v4 API
    _lf_trace_context: Any = None
    # Root observation object
    _lf_root_obs: Any = None

    def _record_lf_span(
        self,
        name: str,
        span_type: str,
        input_data: dict,
        output_data: dict,
        level: str = "DEFAULT",
        model: str | None = None,
        usage: dict | None = None,
    ) -> None:
        """Record a span to Langfuse v4 using start_observation and end()."""
        if not self._lf_client or not self._lf_trace_context:
            return
        try:
            ctx = dict(self._lf_trace_context)
            if self._lf_root_obs and hasattr(self._lf_root_obs, "id"):
                ctx["parent_observation_id"] = self._lf_root_obs.id

            kwargs: dict[str, Any] = {
                "trace_context": ctx,
                "name": name,
                "as_type": span_type,
                "input": input_data,
                "output": output_data,
            }
            if model:
                kwargs["model"] = model
            obs = self._lf_client.start_observation(**kwargs)
            if usage and hasattr(obs, "update"):
                try:
                    obs.update(usage=usage)
                except Exception:
                    pass
            if hasattr(obs, "end"):
                obs.end()
        except Exception as exc:
            logger.debug(f"Langfuse span error ({name}): {exc}")

    def _get_or_create_span(self, name: str) -> SpanRecord:
        if name not in self.spans:
            self.spans[name] = SpanRecord(name=name, start_time=time.perf_counter())
        return self.spans[name]

    # ──────────────────────────────────────────────────────────────────────────
    # Stage recording methods
    # ──────────────────────────────────────────────────────────────────────────

    def record_input_guard(
        self,
        status: str,
        is_valid: bool,
        risk_score: float = 0.0,
        flags: list[str] | None = None,
        reason: str | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        span = self._get_or_create_span("input_guard")
        span.latency_ms = latency_ms
        span.status = "success" if is_valid else "blocked"
        span.data = {
            "validation_status": status,
            "is_valid": is_valid,
            "risk_score": risk_score,
            "flags": flags or [],
            "reason": reason,
        }
        if not is_valid:
            self.status = "blocked"

        self._record_lf_span(
            name="Input Guard",
            span_type="guardrail",
            input_data={"query": self.query},
            output_data=span.data,
        )

    def record_retrieval(
        self,
        query: str,
        retrieval_method: str,
        top_k: int,
        results: list[Any],
        dense_results: list[Any] | None = None,
        lexical_results: list[Any] | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        span = self._get_or_create_span("retrieval")
        span.latency_ms = latency_ms
        span.status = "success"

        formatted_candidates = []
        for r in results:
            res = r.result if hasattr(r, "result") else r
            details = res.provenance.get("score_details", {}) if hasattr(res, "provenance") else {}
            dense_info = details.get("dense", {})
            lex_info = details.get("lexical", {})

            formatted_candidates.append({
                "chunk_id": res.chunk_id,
                "document_id": res.document_id,
                "vendor": res.vendor,
                "page": res.start_page,
                "section": res.section,
                "rank": res.rank,
                "similarity_score": res.score,
                "retrieval_method": res.retrieval_method,
                "dense_score": dense_info.get("score"),
                "dense_rank": dense_info.get("rank"),
                "lexical_score": lex_info.get("score"),
                "lexical_rank": lex_info.get("rank"),
                "content_preview": res.content[:150] + ("..." if len(res.content) > 150 else ""),
            })

        span.data = {
            "query": query,
            "retrieval_method": retrieval_method,
            "top_k_requested": top_k,
            "returned_count": len(results),
            "candidates": formatted_candidates,
        }

        self._record_lf_span(
            name="Retrieval",
            span_type="retriever",
            input_data={"query": query, "method": retrieval_method, "top_k": top_k},
            output_data={
                "candidate_count": len(results),
                "top_candidates": formatted_candidates[:5],
            },
        )

    def record_reranking(
        self,
        initial_candidates: list[Any],
        reranked_candidates: list[Any],
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        latency_ms: float = 0.0,
    ) -> None:
        span = self._get_or_create_span("reranking")
        span.latency_ms = latency_ms
        span.status = "success"

        transitions = []
        for r in reranked_candidates:
            res = r.result if hasattr(r, "result") else r
            init_rk = r.initial_rank if hasattr(r, "initial_rank") else res.rank
            final_rk = r.final_rank if hasattr(r, "final_rank") else 0
            rerank_sc = r.rerank_score if hasattr(r, "rerank_score") else 0.0

            transitions.append({
                "chunk_id": res.chunk_id,
                "document_id": res.document_id,
                "vendor": res.vendor,
                "page": res.start_page,
                "section": res.section,
                "initial_rank": init_rk,
                "final_rank": final_rk,
                "rank_delta": init_rk - final_rk,
                "retrieval_score": res.score,
                "rerank_score": rerank_sc,
            })

        span.data = {
            "model": model_name,
            "initial_count": len(initial_candidates),
            "reranked_count": len(reranked_candidates),
            "ranking_transitions": transitions,
        }

        self._record_lf_span(
            name="Reranking",
            span_type="chain",
            input_data={"candidate_count": len(initial_candidates), "model": model_name},
            output_data={"transitions": transitions},
        )

    def record_context_building(
        self,
        bundle: Any,
        latency_ms: float = 0.0,
    ) -> None:
        span = self._get_or_create_span("context_building")
        span.latency_ms = latency_ms
        span.status = "success"

        context_items = []
        total_chars = 0
        if bundle and hasattr(bundle, "items"):
            for item in bundle.items:
                total_chars += len(item.content)
                context_items.append({
                    "chunk_id": item.chunk_id,
                    "document_id": item.document_id,
                    "vendor": item.vendor,
                    "page": item.page,
                    "section": item.section,
                    "char_count": len(item.content),
                    "security_status": item.security_status,
                })

        est_tokens = max(1, total_chars // 4)
        span.data = {
            "context_chunk_count": len(context_items),
            "context_character_count": total_chars,
            "estimated_tokens": est_tokens,
            "blocked_chunks_count": getattr(bundle, "blocked_chunks_count", 0) if bundle else 0,
            "has_suspicious_chunks": getattr(bundle, "has_suspicious_chunks", False) if bundle else False,
            "context_chunks": context_items,
        }

        self._record_lf_span(
            name="Context Construction",
            span_type="chain",
            input_data={"query": self.query},
            output_data=span.data,
        )

    def record_generation(
        self,
        model: str,
        prompt: str,
        answer: str,
        latency_ms: float = 0.0,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        total_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> None:
        span = self._get_or_create_span("generation")
        span.latency_ms = latency_ms
        span.status = "success"

        if total_tokens is None:
            input_tokens = input_tokens or max(1, len(prompt) // 4)
            output_tokens = output_tokens or max(1, len(answer) // 4)
            total_tokens = input_tokens + output_tokens

        span.data = {
            "model": model,
            "temperature": temperature,
            "prompt_length_chars": len(prompt),
            "answer_length_chars": len(answer),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "answer": answer,
        }

        self._record_lf_span(
            name="LLM Generation",
            span_type="generation",
            input_data={"prompt": prompt[:500]},
            output_data={"answer": answer},
            model=model,
            usage={
                "input": input_tokens,
                "output": output_tokens,
                "total": total_tokens,
            },
        )

    def record_grounding_validation(
        self,
        citations: list[Any],
        evidence_status: str,
        citation_validity: bool = True,
        invalid_citations: list[str] | None = None,
        scope_violations: list[str] | None = None,
        unsupported_claims: list[str] | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        span = self._get_or_create_span("grounding_validation")
        span.latency_ms = latency_ms
        span.status = "success" if citation_validity else "warning"

        cited_ids = [c.chunk_id if hasattr(c, "chunk_id") else str(c) for c in citations]

        span.data = {
            "grounding_status": evidence_status,
            "citation_validity": citation_validity,
            "citation_count": len(citations),
            "cited_chunk_ids": cited_ids,
            "invalid_citations": invalid_citations or [],
            "scope_violations": scope_violations or [],
            "unsupported_claims": unsupported_claims or [],
        }

        self._record_lf_span(
            name="Grounding & Citation Verification",
            span_type="evaluator",
            input_data={"citations_provided": cited_ids},
            output_data=span.data,
        )

    def record_output_guard(
        self,
        passed: bool,
        flags: list[str] | None = None,
        reasons: list[str] | None = None,
        final_answer: str = "",
        latency_ms: float = 0.0,
    ) -> None:
        span = self._get_or_create_span("output_guard")
        span.latency_ms = latency_ms
        span.status = "success" if passed else "blocked"
        span.data = {
            "passed": passed,
            "flags": flags or [],
            "reasons": reasons or [],
        }
        self.final_answer = final_answer

        self._record_lf_span(
            name="Output Guard",
            span_type="guardrail",
            input_data={"candidate_answer": final_answer[:200]},
            output_data=span.data,
        )

    def record_error(self, stage: str, exc: Exception) -> None:
        """Record an unhandled exception in a stage without swallowing it."""
        span = self._get_or_create_span(stage)
        span.status = "error"
        span.error = f"{type(exc).__name__}: {exc}"
        self.status = "error"

        if self._lf_client and self._lf_trace_context:
            try:
                self._lf_client.start_observation(
                    trace_context=self._lf_trace_context,
                    name=f"Error: {stage}",
                    as_type="span",
                    input={"stage": stage},
                    output={"error": span.error},
                )
            except Exception:
                pass

    def end_trace(self, status: str | None = None, total_latency_ms: float | None = None) -> None:
        """Finalize trace status and flush to Langfuse."""
        if status:
            self.status = status
        elif self.status == "in_progress":
            self.status = "success"

        if total_latency_ms is not None:
            self.total_latency_ms = total_latency_ms
        else:
            self.total_latency_ms = round((time.time() - self.timestamp) * 1000.0, 2)

        if self._lf_client:
            try:
                if self._lf_root_obs and hasattr(self._lf_root_obs, "update"):
                    self._lf_root_obs.update(
                        output={"answer": self.final_answer, "status": self.status, "latency_ms": self.total_latency_ms},
                    )
                if self._lf_root_obs and hasattr(self._lf_root_obs, "end"):
                    self._lf_root_obs.end()
            except Exception:
                pass
            try:
                self._lf_client.flush()
            except Exception as exc:
                logger.debug(f"Langfuse flush error: {exc}")


class LangfuseManager:
    """Manages Langfuse client connection and local in-memory trace history."""

    def __init__(self) -> None:
        self._client: Any = None
        self._enabled: bool = False
        self._history: deque[RAGTrace] = deque(maxlen=50)
        self._init_client()

    def _init_client(self) -> None:
        """Check credentials and initialize Langfuse SDK v4 client if configured."""
        enabled_env = os.getenv("LANGFUSE_ENABLED", "true").lower() in ("true", "1", "yes")
        public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
        secret_key = os.getenv("LANGFUSE_SECRET_KEY")
        base_url = os.getenv("LANGFUSE_BASE_URL", DEFAULT_LANGFUSE_BASE_URL)

        if not enabled_env:
            logger.info("Langfuse observability is disabled (LANGFUSE_ENABLED=false).")
            return

        if not public_key or not secret_key:
            logger.info("Langfuse credentials not set. Traces stored in local memory only.")
            return

        try:
            from langfuse import Langfuse
            self._client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=base_url,
            )
            # Verify connection with auth check
            self._client.auth_check()
            self._enabled = True
            logger.info(f"Langfuse v4 client connected to {base_url}")
        except Exception as exc:
            logger.warning(f"Langfuse client init failed: {exc}. Using local memory tracing.")
            self._client = None
            self._enabled = False

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def start_trace(self, query: str, metadata: dict[str, Any] | None = None) -> RAGTrace:
        """Start a new RAG execution trace using Langfuse v4 API."""
        meta = {
            "project_name": PROJECT_NAME,
            "pipeline_version": PIPELINE_VERSION,
            "prompt_version": PROMPT_VERSION,
            "environment": os.getenv("APP_ENV", "development"),
            "embedding_model": os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"),
            "generation_model": os.getenv("LLM_MODEL", "extractive-synthesizer"),
            **(metadata or {}),
        }

        lf_trace_id = None
        lf_trace_context = None
        lf_root_obs = None
        lf_url = None

        if self._enabled and self._client:
            try:
                # Langfuse v4: create a trace ID, then open a root observation
                lf_trace_id = self._client.create_trace_id(seed=query + str(time.time()))
                lf_trace_context = {"trace_id": lf_trace_id}

                # Open root span representing the full RAG query
                lf_root_obs = self._client.start_observation(
                    trace_context=lf_trace_context,
                    name="procurement_rag_query",
                    as_type="agent",
                    input={"query": query},
                    output=None,
                )

                # Generate trace URL
                try:
                    lf_url = self._client.get_trace_url(trace_id=lf_trace_id)
                except Exception:
                    base_url = os.getenv("LANGFUSE_BASE_URL", DEFAULT_LANGFUSE_BASE_URL).rstrip("/")
                    lf_url = f"{base_url}/traces/{lf_trace_id}"

            except Exception as exc:
                logger.debug(f"Langfuse trace start error: {exc}")
                lf_trace_id = None
                lf_trace_context = None
                lf_root_obs = None
                lf_url = None

        trace_id = lf_trace_id or str(uuid.uuid4())
        trace = RAGTrace(
            trace_id=trace_id,
            query=query,
            metadata=meta,
            langfuse_url=lf_url,
        )
        trace._lf_client = self._client if self._enabled else None
        trace._lf_trace_context = lf_trace_context
        trace._lf_root_obs = lf_root_obs

        self._history.appendleft(trace)
        return trace

    def get_recent_traces(self, limit: int = 20) -> list[RAGTrace]:
        return list(self._history)[:limit]

    def get_trace(self, trace_id: str) -> RAGTrace | None:
        for t in self._history:
            if t.trace_id == trace_id:
                return t
        return None

    def clear(self) -> None:
        self._history.clear()


# ──────────────────────────────────────────────────────────────────────────────
# Global singleton
# ──────────────────────────────────────────────────────────────────────────────

_manager = LangfuseManager()


def get_langfuse_manager() -> LangfuseManager:
    return _manager


def start_rag_trace(query: str, metadata: dict[str, Any] | None = None) -> RAGTrace:
    return _manager.start_trace(query=query, metadata=metadata)


def get_recent_traces(limit: int = 20) -> list[RAGTrace]:
    return _manager.get_recent_traces(limit=limit)


def get_trace(trace_id: str) -> RAGTrace | None:
    return _manager.get_trace(trace_id=trace_id)
