# Procurement RAG Project Tracker (`track.md`)

## Ingestion Pipeline Status

`[PDF / DOCX / XLSX / CSV]` $\rightarrow$ `[Parse]` $\rightarrow$ `[Normalize]` $\rightarrow$ `[Structure]` $\rightarrow$ `[Metadata]` $\rightarrow$ `[Chunks]` $\rightarrow$ `[PostgreSQL]`

| Stage | Status | Notes |
| :--- | :---: | :--- |
| **1. Source Formats** | 🟡 Partial | **PDF**: Fully working.<br>**DOCX / XLSX / CSV**: File validation & extension detection enabled, parsers pending. |
| **2. Parse** | 🟢 Complete | Integrated with **LlamaParse API** for high-accuracy text, table, and OCR extraction. |
| **3. Normalize** | 🟢 Complete | Converts raw Markdown into standardized block elements (`heading`, `paragraph`, `list`, `table`). |
| **4. Structure** | 🟢 Complete | Canonical Pydantic models (`Document`, `DocumentElement`, `ElementType`). |
| **5. Metadata & Provenance** | 🟢 Complete | Tracks `source_path`, `parser`, `page_number`, `order`, `element_id`, `ingested_at`, `page_count`, `element_count`. |
| **6. Chunks** | 🟢 Complete | Structure-aware chunking (`app/chunking.py`) preserving tables, headings, element order, page ranges, and provenance. |
| **7. Embeddings + Vector Store** | 🟢 Complete | `sentence-transformers/all-MiniLM-L6-v2` + local persistent ChromaDB (`app/vector_store.py`). 347 chunks indexed, semantic retrieval working. |

---

## What Works Currently (Verified & Tested)

- **File Validation Layer (`app/ingestion.py`)**: Validates file existence, non-empty status, readable permissions, and allowed extensions (`.pdf`, `.docx`, `.xlsx`).
- **LlamaParse Ingestion Engine**:
  - Successfully processes text + table PDFs (`procurement_text_table.pdf`: 81 pages, 1,024 elements).
  - Successfully processes scanned / image OCR PDFs (`procurement_scanned.pdf`: 2 pages, 25 elements).
- **Structure-Aware Chunking (`app/chunking.py`)**:
  - `Chunk` Pydantic model (`chunk_id`, `document_id`, `content`, `element_ids`, `element_types`, `page_numbers`, `start_page`, `end_page`, `char_count`, `metadata`).
  - Table preservation (tables kept intact as standalone chunks unless exceeding max character limit, then split cleanly by rows).
  - Heading + content grouping (headings kept attached to following content).
  - `procurement_text_table.pdf` $\rightarrow$ 328 retrieval-ready chunks.
  - `procurement_scanned.pdf` $\rightarrow$ 19 retrieval-ready chunks.
- **Canonical Model Schema (`app/models.py`)**:
  - `Document`: Container with `document_id`, `filename`, `file_type`, `source_path`, `metadata`, `elements`.
  - `DocumentElement`: Individual element with `element_id`, `document_id`, `element_type`, `content`, `order`, `page_number`, `metadata`.
  - `Chunk`: Retrieval-ready chunk with full provenance and structural bounds.
- **Automated Test Suite (`pytest`)**: **24/24 tests passing** (`tests/test_models.py`, `tests/test_ingestion.py`, `tests/test_chunking.py`).
- **CLI & Verification Scripts**: `app/main.py` entrypoint and `scripts/test_ingestion.py` integration test script.

