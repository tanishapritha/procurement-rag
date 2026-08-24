# Procurement RAG Project Tracker (`track.md`)

## Ingestion Pipeline Status

`[PDF / DOCX / XLSX / CSV]` $\rightarrow$ `[Parse]` $\rightarrow$ `[Normalize]` $\rightarrow$ `[Structure]` $\rightarrow$ `[Metadata]` $\rightarrow$ `[Chunks]` $\rightarrow$ `[PostgreSQL]`

| Stage | Status | Notes |
| :--- | :---: | :--- |
| **1. Source Formats** | 🟢 Complete | Full support for **PDF**, **DOCX**, **XLSX**, **CSV**, **JPG / PNG**, **ZIP** archives with structured errors and complete provenance. |
| **2. Parse** | 🟢 Complete | Integrated with **LlamaParse API** for high-accuracy text, table, and OCR extraction + local native parsers for Office & tabular formats. |
| **3. Normalize** | 🟢 Complete | Converts raw Markdown into standardized block elements (`heading`, `paragraph`, `list`, `table`). |
| **4. Structure** | 🟢 Complete | Canonical Pydantic models (`Document`, `DocumentElement`, `ElementType`). |
| **5. Metadata & Provenance** | 🟢 Complete | Tracks `source_path`, `parser`, `page_number`, `order`, `element_id`, `ingested_at`, `page_count`, `element_count`. |
| **6. Chunks** | 🟢 Complete | Structure-aware chunking (`app/chunking.py`) preserving tables, headings, element order, page ranges, and provenance. |
| **7. Embeddings + Vector Store** | 🟢 Complete | `sentence-transformers/all-MiniLM-L6-v2` + local persistent ChromaDB (`app/vector_store.py`). 347 chunks indexed, semantic retrieval working. |
| **8. Retrieval & Reranking** | 🟢 Complete | Hybrid search (Dense vector + BM25 lexical with Reciprocal Rank Fusion) + Cross-Encoder Reranking (`app/retrieval.py`, `app/reranking.py`). |
| **9. Grounded Generation** | 🟢 Complete | Grounded synthesis with citation extraction mapping claims to source chunk IDs (`app/generation.py`). |
| **10. Guardrails + Security** | 🟢 Complete | Input validation, document prompt-injection detection, resource limits, access scoping abstraction, NeMo Guardrails adapter, citation audit, and output leakage protection (`app/security/`, `app/guardrails/`). |
| **11. Evals + Observability** | 🟢 Complete | End-to-end Langfuse tracing (one trace per query), per-stage spans (Input Guard, Retrieval, Reranking, Context, Generation, Grounding, Output Guard), latency tracking, token recording, Streamlit trace inspector (`app/observability/langfuse.py`, `ui/main.py`). |
| **12. Eval Metrics** | ⚪ Next | Automated retrieval evals (Recall@k, MRR, NDCG@k) and generation faithfulness evals (DeepEval NLI-based) against labelled procurement test set. |
| **12. Production** | ⚪ Next | Production packaging, containerization, and monitoring. |

---

## What Works Currently (Verified & Tested)

- **Defense-in-Depth Security & Guardrails Layer (`app/security/`, `app/guardrails/`)**:
  - **Input Guard (`app/security/input.py`)**: Deterministic validation checking for empty queries, character length limits (≤1000 chars), control character sanitization, in-memory sliding-window rate limiting, and multi-pattern prompt injection / jailbreak detection.
  - **Document & File Security Limits (`app/security/files.py`)**: Enforces file upload boundaries (≤20 MB), archive decompression size limits (≤100 MB), entry count limits (≤500 entries), nested archive blocking, and zip-bomb compression ratio protection.
  - **Access Control Boundary (`app/security/access.py`)**: Explicit `AccessScope` abstraction (`tenant_id`, `document_ids`, `vendor_ids`, `allowed_scopes`) enforced directly inside retrieval and vector store filtering.
  - **Document Prompt Injection Scanner (`app/security/prompt_injection.py`)**: Scans all uploaded and retrieved document text as UNTRUSTED DATA, classifying blocks as `SAFE`, `SUSPICIOUS`, or `BLOCKED` to stop indirect prompt injection without false-positiving standard procurement contract clauses.
  - **NVIDIA NeMo Guardrails Adapter (`app/guardrails/config.yml`, `app/guardrails/nemo.py`)**: Declarative YAML configuration defining input rails, untrusted context isolation, and output checks, backed by a deterministic offline execution engine.
  - **Evidence Boundary & Prompt Isolation (`app/guardrails/evidence.py`)**: Wraps retrieved candidates in untrusted boundaries (`=== UNTRUSTED DOCUMENT EVIDENCE ===`), preventing the LLM from executing directives embedded inside document text.
  - **Citation Verification & Output Guard (`app/guardrails/citations.py`, `app/guardrails/output.py`)**: Audits 100% of answer citations against retrieved candidates in active access scope, blocks system prompt leakage, and guarantees safe degradation to `"Based on the provided documents, there is insufficient evidence to answer this question."` when evidence is insufficient or ungrounded.
  - **Streamlit Guardrails Engineering Page (`ui/main.py`)**: Visual architecture overview + interactive test runner covering Normal Query, Prompt Injection, Malicious Document Injection, Insufficient Evidence, and Invalid Citation scenarios.

- **Multi-Format Parsing & Routing Layer (`app/parsers/`, `app/ingestion.py`)**:
  - Full support for **PDF**, **DOCX**, **XLSX**, **CSV**, **JPG/PNG**, **ZIP archives**.
  - Registered through `ParserRouter` with structured error handling (`UnsupportedFormatError`, `CorruptFileError`, `InvalidEncodingError`, `PasswordProtectedError`, `EmptyDocumentError`, `ArchiveSecurityError`).
  - Safe ZIP extraction with **Zip-Slip path-traversal prevention** and archive provenance tracking.
- **LlamaParse Ingestion Engine**:
  - Successfully processes text + table PDFs (`procurement_text_table.pdf`: 81 pages, 1,024 elements).
  - Successfully processes scanned / image OCR PDFs (`procurement_scanned.pdf`: 2 pages, 25 elements).
- **Structure-Aware Chunking Engine (`app/chunking.py`)**:
  - `Chunk` Pydantic model (`chunk_id`, `document_id`, `content`, `element_ids`, `element_types`, `page_numbers`, `start_page`, `end_page`, `char_count`, `section`, `parent_section`, `vendor`, `document_type`, `chunk_type`, `metadata`).
  - Configurable through `ChunkingConfig` (`max_chunk_chars`, `min_chunk_chars`, `overlap_chars`, `preserve_tables`, `table_repeat_headers`, `include_section_context`).
  - Table preservation (small tables kept intact; oversized tables cleanly split across rows while repeating markdown header blocks).
  - Heading + clause grouping (numbered clauses like `12.1` and section headings kept attached to subsequent paragraphs).
  - Benchmark utility `compare_chunking_strategies()` and inspection utility `inspect_document_chunks()`.
- **Canonical Model Schema (`app/models.py`)**:
  - `Document`: Container with `document_id`, `filename`, `file_type`, `source_path`, `metadata`, `elements`.
  - `DocumentElement`: Individual element with `element_id`, `document_id`, `element_type`, `content`, `order`, `page_number`, `metadata`.
  - `Chunk`: Retrieval-ready chunk with full provenance and structural bounds.
- **Automated Test Suite (`pytest`)**: **97/97 tests passing** (`tests/test_models.py`, `tests/test_ingestion.py`, `tests/test_chunking.py`, `tests/test_parsers.py`, `tests/test_db.py`, `tests/test_embeddings.py`, `tests/test_vector_store.py`, `tests/test_security.py`, `tests/test_guardrails.py`, `tests/test_observability.py`).
- **Langfuse Observability (`app/observability/langfuse.py`)**:
  - Every RAG query creates exactly **one trace** with ordered nested spans for each pipeline stage.
  - **Span stages tracked**: Input Guard, Retrieval, Reranking, Context Building, Generation, Grounding & Citation Validation, Output Guard.
  - **Retrieval span**: captures `chunk_id`, `document_id`, `vendor`, `page`, `section`, `rank`, `similarity_score`, `dense_score`, `lexical_score` for every candidate.
  - **Reranking span**: captures `initial_rank → final_rank`, `rank_delta` (promoted/demoted), `retrieval_score`, `rerank_score`.
  - **Context span**: records exact chunk IDs sent to the LLM, `total_characters`, `estimated_tokens`, `blocked_chunks_count`.
  - **Generation span**: records `model`, `temperature`, `input_tokens`, `output_tokens`, `total_tokens`, `latency_ms`, full answer text.
  - **Grounding span**: records `grounding_status` (`supported` / `insufficient_evidence` / `unverified`), `citation_validity`, `cited_chunk_ids`, `invalid_citations`.
  - **Output Guard span**: records `passed`, `flags`, `reasons`, final guarded answer.
  - Graceful fallback when Langfuse is unconfigured: traces stored in local in-memory `deque(maxlen=50)`.
  - Toggle with `LANGFUSE_ENABLED=true/false` in `.env`. RAG behavior unchanged when disabled.
- **Streamlit Evals + Obs Page (`ui/main.py`)**:
  - Shows recent RAG traces with status, latency, and query.
  - Selectable trace detail view with 7-tab stage inspector (Input Guard → Output Guard).
  - Tables showing Top-K retrieval candidates with scores and Reranking before/after transitions.
  - "View in Langfuse" link when cloud credentials are configured.
  - "Run Sample Traced Query" button to bootstrap traces in an empty session.
- **CLI & Streamlit Interfaces**: `app/main.py` entrypoint and interactive Streamlit dashboard (`app_ui.py`).

---

## Files to Test in Streamlit (`app_ui.py`)

Checklist of 6 file types to test through the Streamlit engineering interface:

- [ ] **1. Word Contract (`.docx`)**
  - Example: Master Services Agreement / Statement of Work.
  - Verifies: Headings, numbered/bulleted clause lists, and pricing table formatting.
- [ ] **2. Multi-Sheet Spreadsheet (`.xlsx`)**
  - Example: Workbook with Sheet 1 (*Vendor Profile*) & Sheet 2 (*Itemized Rate Card*).
  - Verifies: Multi-sheet splitting, sheet name provenance, and logical page numbers.
- [ ] **3. Tabular Data (`.csv`)**
  - Example: Product catalog or procurement item schedule with headers.
  - Verifies: Delimiter sniffing (comma/semicolon), encoding detection, and markdown table rendering.
- [ ] **4. Scanned Document / Receipt (`.jpg` / `.png`)**
  - Example: Photo or scan of a paper invoice or receipt.
  - Verifies: Image magic-byte validation and LlamaParse OCR text/table extraction.
- [ ] **5. Procurement PDF (`.pdf`)**
  - Example: Standard PDF contract or scanned procurement agreement.
  - Verifies: Page label extraction, section headings, and OCR block conversion.
- [ ] **6. Compressed Archive Bundle (`.zip`)**
  - Example: ZIP archive containing multiple documents (e.g., RFP `.docx` + pricing `.xlsx`).
  - Verifies: Safe extraction, Zip-Slip prevention, recursive routing, and archive entry provenance.

