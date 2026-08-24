"""Unit tests for Langfuse observability and RAG tracing layer."""

import os
from unittest.mock import MagicMock, patch

import pytest

from app.generation import Citation, GroundedGenerator
from app.guardrails.evidence import prepare_evidence_bundle
from app.observability.langfuse import (
    LangfuseManager,
    RAGTrace,
    get_langfuse_manager,
    get_recent_traces,
    get_trace,
    start_rag_trace,
)
from app.retrieval import RetrievalMethod, RetrievalResult


@pytest.fixture(autouse=True)
def clean_trace_history():
    """Reset trace history between tests."""
    mgr = get_langfuse_manager()
    mgr.clear()
    yield
    mgr.clear()


@pytest.fixture
def mock_retrieval_results():
    return [
        RetrievalResult(
            chunk_id="chunk_101",
            content="Deliverable 1: Mobile application core release by Month 3.",
            document_id="contract_spec",
            section="Deliverables",
            page_numbers=[2],
            start_page=2,
            end_page=2,
            score=0.88,
            rank=1,
            retrieval_method=RetrievalMethod.HYBRID,
        ),
        RetrievalResult(
            chunk_id="chunk_102",
            content="Payment Term: Net 30 days upon invoice approval.",
            document_id="contract_spec",
            section="Payment",
            page_numbers=[5],
            start_page=5,
            end_page=5,
            score=0.72,
            rank=2,
            retrieval_method=RetrievalMethod.HYBRID,
        ),
    ]


def test_start_rag_trace():
    """Starting a trace records query and initializes metadata."""
    trace = start_rag_trace("What is the payment term?")
    assert isinstance(trace, RAGTrace)
    assert trace.query == "What is the payment term?"
    assert trace.status == "in_progress"
    assert "project_name" in trace.metadata

    # Assert trace exists in recent traces
    recent = get_recent_traces()
    assert len(recent) == 1
    assert recent[0].trace_id == trace.trace_id


def test_record_retrieval_span(mock_retrieval_results):
    """Retrieval span captures top-k chunks, ranks, and scores."""
    trace = start_rag_trace("What is the deliverable?")
    trace.record_retrieval(
        query="What is the deliverable?",
        retrieval_method="hybrid",
        top_k=2,
        results=mock_retrieval_results,
        latency_ms=12.5,
    )

    span = trace.spans.get("retrieval")
    assert span is not None
    assert span.latency_ms == 12.5
    assert span.data["retrieval_method"] == "hybrid"
    assert len(span.data["candidates"]) == 2
    assert span.data["candidates"][0]["chunk_id"] == "chunk_101"
    assert span.data["candidates"][0]["similarity_score"] == 0.88


def test_record_reranking_span(mock_retrieval_results):
    """Reranking span captures before vs after ranking transitions."""
    trace = start_rag_trace("Query")

    # Simulate reranker promoting chunk_102 over chunk_101
    mock_reranked = [
        MagicMock(
            result=mock_retrieval_results[1],
            initial_rank=2,
            final_rank=1,
            rerank_score=0.95,
        ),
        MagicMock(
            result=mock_retrieval_results[0],
            initial_rank=1,
            final_rank=2,
            rerank_score=0.60,
        ),
    ]

    trace.record_reranking(
        initial_candidates=mock_retrieval_results,
        reranked_candidates=mock_reranked,
        latency_ms=25.0,
    )

    span = trace.spans.get("reranking")
    assert span is not None
    assert span.latency_ms == 25.0
    transitions = span.data["ranking_transitions"]
    assert len(transitions) == 2
    # chunk_102 promoted from 2 to 1 (delta = +1)
    assert transitions[0]["chunk_id"] == "chunk_102"
    assert transitions[0]["rank_delta"] == 1


def test_record_context_building(mock_retrieval_results):
    """Context building span captures exact chunks sent to LLM."""
    trace = start_rag_trace("Deliverables query")
    bundle = prepare_evidence_bundle(mock_retrieval_results, query="Deliverables query")

    trace.record_context_building(bundle=bundle, latency_ms=5.0)

    span = trace.spans.get("context_building")
    assert span is not None
    assert span.data["context_chunk_count"] == 2
    assert span.data["context_character_count"] > 0
    assert len(span.data["context_chunks"]) == 2


def test_record_generation_span():
    """Generation span captures model, tokens, and response."""
    trace = start_rag_trace("Query")
    trace.record_generation(
        model="gpt-4o-mini",
        prompt="=== SYSTEM ...",
        answer="The deliverable is due in Month 3 [chunk_101].",
        latency_ms=210.0,
        input_tokens=150,
        output_tokens=30,
        total_tokens=180,
    )

    span = trace.spans.get("generation")
    assert span is not None
    assert span.data["model"] == "gpt-4o-mini"
    assert span.data["total_tokens"] == 180


def test_record_grounding_validation():
    """Grounding validation span records citation validity and status."""
    trace = start_rag_trace("Query")
    citations = [
        Citation(chunk_id="chunk_101", document="contract_spec", snippet="Deliverable 1...")
    ]

    trace.record_grounding_validation(
        citations=citations,
        evidence_status="supported",
        citation_validity=True,
        latency_ms=2.0,
    )

    span = trace.spans.get("grounding_validation")
    assert span is not None
    assert span.data["grounding_status"] == "supported"
    assert span.data["citation_validity"] is True
    assert span.data["cited_chunk_ids"] == ["chunk_101"]


def test_record_error_in_trace():
    """Unhandled error is captured in trace without breaking execution."""
    trace = start_rag_trace("Failing query")
    try:
        raise ValueError("Simulated network timeout")
    except Exception as exc:
        trace.record_error("retrieval", exc)

    assert trace.status == "error"
    span = trace.spans.get("retrieval")
    assert span is not None
    assert span.status == "error"
    assert "Simulated network timeout" in span.error


def test_grounded_generator_populates_trace_end_to_end(mock_retrieval_results):
    """GroundedGenerator executes with full trace creation."""
    generator = GroundedGenerator()
    trace = start_rag_trace("What is the mobile deliverable?")

    ans = generator.generate_answer(
        question="What is the mobile deliverable?",
        evidence=mock_retrieval_results,
        trace=trace,
    )

    assert ans.evidence_status == "supported"
    assert trace.status == "supported"
    assert "input_guard" in trace.spans
    assert "context_building" in trace.spans
    assert "generation" in trace.spans
    assert "grounding_validation" in trace.spans
    assert "output_guard" in trace.spans


def test_disabled_langfuse_does_not_break_application(mock_retrieval_results):
    """Disabling Langfuse via env var runs gracefully without raising errors."""
    with patch.dict(os.environ, {"LANGFUSE_ENABLED": "false"}):
        mgr = LangfuseManager()
        assert mgr.is_enabled is False

        trace = mgr.start_trace("Test query")
        generator = GroundedGenerator()
        ans = generator.generate_answer(
            question="What is the mobile deliverable?",
            evidence=mock_retrieval_results,
            trace=trace,
        )
        assert ans.evidence_status == "supported"
        assert trace.status == "supported"
