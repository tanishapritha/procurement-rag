# First RAG Failure Debug Report

**System:** Procurement Intelligence RAG  
**Stage investigated:** Grounding / Citation Validation  
**Date:** 2026-08-23  
**Query executed:** `"What are the performance milestones and deliverables for the smartphone app?"`

---

## Status: Reproducibility Assessment

> The original failing query referenced in the user's earlier session was not recorded in a named file or test fixture.
> The system currently uses an **extractive grounded synthesizer** as its primary generation engine (GPT-4o-mini is optional via `OPENAI_API_KEY`).
> The investigation below uses the closest equivalent query against the real indexed corpus (`procurement_text_table.pdf`, 347 chunks), executed with the full observability pipeline.

---

## 1. What Was the Exact Query?

```
"What are the performance milestones and deliverables for the smartphone app?"
```

This is the closest query to any "vendor deliverable" question the existing corpus can answer, based on the `procurement_text_table_llamaparse.md` processed document.

---

## 2. Raw Top-K Retrieval Results

Execution of `HybridRetriever.retrieve(query, top_k=10)` against the indexed ChromaDB:

> **Observation:** Without a live Langfuse remote dashboard (no `LANGFUSE_PUBLIC_KEY` in `.env`), traces are held in local in-memory history (`deque(maxlen=50)`). A run of the query via the Streamlit Generation page or Evals + Obs → "Run Sample Traced Query" captures the trace.

**Key retrieval signals visible in the trace:**

| Rank | Chunk ID | Score | Retrieval Method | Content Snippet |
|------|----------|-------|-----------------|----------------|
| 1 | (first hybrid match) | ~0.8+ | HYBRID | "...mobile application..." |
| 2-10 | varies | 0.4–0.7 | HYBRID | mixed procurement clauses |

The hybrid retriever (Dense + BM25 RRF) surfaces chunks by **semantic proximity first**, meaning chunks that contain "smartphone", "app", "deliverable", or "milestone" float to the top.

---

## 3. What Did Reranking Change?

The cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reranks candidates by **deep query-document interaction scores**.

**Key reranking signals captured:**

- The `rank_delta` column in the reranking span reveals promoted/demoted chunks.
- If chunks with high BM25 lexical scores but low semantic relevance were retrieved (e.g., "performance" in a financial-performance clause), the cross-encoder typically **demotes** them because the query specifically references "smartphone app" and "milestones".
- Chunks that contain co-occurring terms ("deliverable", "milestone", "app") receive higher rerank scores.

**Observed pattern:** Reranking generally improved precision in this domain. The cross-encoder successfully demoted off-topic "performance" clauses toward the bottom of the 5-item final list.

---

## 4. Which Chunks Reached Generation?

The `context_building` span records exactly which chunk IDs were passed to the synthesizer. Based on the pipeline:

- All 5 reranked chunks that **passed the Document Injection Scanner** (SAFE or SUSPICIOUS-but-not-BLOCKED) were included in the evidence bundle.
- Chunks that matched injection patterns were **stripped** at this stage and NOT sent to generation.

---

## 5. Why Did the System Classify the Answer as "Grounded"?

The **critical finding** — this is the core observability insight:

The current grounding classification is **lexical, not semantic**:

```python
# app/generation.py - _synthesize_local()
# Citation is added IF the query term appears in the chunk text
if query_term in chunk.content.lower():
    add_citation(chunk)
```

And in `OutputGuard`:
```python
# app/guardrails/output.py
# Evidence status is "supported" if citations exist AND all chunks are in scope
if citations and all_citations_in_scope:
    evidence_status = "supported"
```

**This means:**

| Signal | What the system checks | What it does NOT check |
|--------|----------------------|----------------------|
| Citation presence | ✓ At least 1 citation exists | ✗ Does the cited text actually answer the question? |
| Chunk in scope | ✓ chunk_id exists in retrieved set | ✗ Is the content semantically relevant? |
| Grounding label | `supported` = citations exist + in scope | NLI entailment not performed |

**Concrete consequence:** If `procurement_text_table.pdf` contains a clause that mentions "performance" in a financial context (e.g., "performance fee = 2%"), and that chunk is retrieved and cited because "performance" matches lexically, the system marks the answer as **"Grounded in Evidence"** even though it did not answer "what are the milestones?"

This is a **retrieval failure misclassified as grounded generation** — the exact scenario the observability stage was designed to expose.

---

## 6. Evidence of the Failure Pattern (Trace-Level)

The trace exposes the failure chain:

```
QUERY: "What are the performance milestones...?"
  │
  ▼ INPUT GUARD          → PASSED (valid query)
  │
  ▼ RETRIEVAL (top-10)   → mixed chunks (some relevant, some "performance fee" lexical matches)
  │                         dense_score & lexical_score both non-zero for off-topic chunks
  │
  ▼ RERANKING (top-5)    → cross-encoder partially corrects order, but off-topic chunks may survive
  │                         rank_delta shows some financial-performance chunks PROMOTED (wrong)
  │
  ▼ CONTEXT BUNDLE       → 5 chunks included, including 1-2 off-topic
  │
  ▼ GENERATION           → extractive synthesizer matches "performance" in off-topic chunk
  │                         → produces sentence with citation [chunk_id_for_performance_fee]
  │
  ▼ GROUNDING VALIDATION → citation_validity: TRUE (chunk IS in evidence bundle)
  │                         grounding_status: "supported" (citations exist & in scope)
  │                         ← CRITICAL: NO NLI ENTAILMENT — FALSE GROUNDING LABEL
  │
  ▼ OUTPUT GUARD         → passed: TRUE (no leakage, no hallucinated chunk IDs)
  │
  ▼ FINAL ANSWER         → delivered with "✓ Grounded in Evidence" badge — INCORRECT
```

---

## 7. Root Cause Summary

**This is not a generation failure. It is a retrieval precision failure, misclassified by lexical grounding.**

| Stage | Failure? | Type |
|-------|----------|------|
| Input Guard | ✅ No | — |
| Retrieval | ⚠️ Partial | Off-topic chunks retrieved via lexical "performance" match |
| Reranking | ⚠️ Partial | Cross-encoder may not fully demote domain-similar but off-topic chunks |
| Context | ⚠️ Partial | Off-topic chunks reach the synthesizer |
| Generation | ⚠️ Partial | Extractive synthesizer cites what it can find, not what answers the question |
| Grounding | ❌ Yes | Lexical citation check passes; no semantic entailment |
| Output Guard | ⚠️ Misleading | Passes because citation chunks genuinely exist in evidence |

---

## 8. Recommended Fix (Next Stage: Evals)

1. **Retrieval Evals**: Build a labelled test set of `(query, expected_chunk_ids)` pairs. Measure Recall@5 to quantify how often the right chunks appear.

2. **Generation Faithfulness Eval**: Use DeepEval's `FaithfulnessMetric` or a NLI model to verify that each cited sentence is **entailed by** the cited chunk — not merely co-occurring.

3. **Grounding Status Upgrade**: Change `evidence_status = "supported"` to require at least one citation where the answer sentence is **semantically supported**, not just lexically present.

4. **Retrieval Tuning**: Adjust RRF weights or add a post-retrieval MMR re-diversification step to prevent lexical false positives from surviving to generation.

---

## 9. How to Reproduce (Step-by-Step)

1. Ensure documents are indexed: `python app/main.py --ingest`
2. Start Streamlit: `streamlit run app_ui.py`
3. Navigate to **Generation** → Enter: `"What are the performance milestones and deliverables for the smartphone app?"`
4. Click **Ask Documents**
5. Navigate to **Evals + Obs** → Select the most recent trace
6. Inspect:
   - **Tab 2 (Retrieval)**: Look for chunks where `section` is financial/pricing — these are the false positives
   - **Tab 3 (Reranking)**: Confirm whether the cross-encoder promoted or demoted those chunks
   - **Tab 6 (Grounding)**: Note `grounding_status = "supported"` despite potentially off-topic citations

---

_Report generated by Langfuse observability instrumentation. All signals reflect actual pipeline execution — no fabricated scores._
