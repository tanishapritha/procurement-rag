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

---

## What Works Currently (Verified & Tested)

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
- **Automated Test Suite (`pytest`)**: **44/44 tests passing** (`tests/test_models.py`, `tests/test_ingestion.py`, `tests/test_chunking.py`, `tests/test_parsers.py`, `tests/test_db.py`, `tests/test_embeddings.py`, `tests/test_vector_store.py`).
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

