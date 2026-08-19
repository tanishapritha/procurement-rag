# Procurement Intelligence AI

A Python project for building procurement document intelligence capabilities.

## Architecture

![System Architecture](architecture.png)

## Supported Source Formats

| Format | Extension | Extraction & Parsing Strategy | Output & Provenance |
| :--- | :--- | :--- | :--- |
| **PDF** | `.pdf` | LlamaParse cloud OCR + table & text parser | Headings, paragraphs, markdown tables, exact page numbers |
| **DOCX** | `.docx` | `python-docx` sequential body element walker | Headings, paragraphs, bullet/numbered lists, markdown tables, section tracking |
| **XLSX** | `.xlsx` | `openpyxl` multi-sheet reader | Sheet headings (`# Sheet: <name>`), markdown tables, sheet name provenance, row/col counts |
| **CSV** | `.csv` | Multi-encoding detector (`utf-8`, `latin-1`, `cp1252`, etc.) + `csv.Sniffer` delimiter | Canonical table element, encoding & delimiter metadata, row/col counts |
| **Images** | `.jpg`, `.jpeg`, `.png` | Header signature validation + LlamaParse OCR | Headings, paragraphs, tables, image provenance |
| **ZIP Archives** | `.zip` | Safe archive inspection + Zip-Slip path traversal shield | Recursively routes contained supported files, preserves `archive_source` & `archive_entry` |

## Ingestion Pipeline Flow

```text
Source Document (.pdf, .docx, .xlsx, .csv, .jpg, .png, .zip)
                      │
                      ▼
          File Validation & Security Check
    (existence, readability, zip-slip, header check)
                      │
                      ▼
          Format Detection & Dispatcher
         (ParserRouter -> Specific BaseParser)
                      │
                      ▼
         Normalized Block Classification
         (HEADING, PARAGRAPH, LIST, TABLE)
                      │
                      ▼
            Canonical Document Model
          (Document -> DocumentElement)
                      │
                      ▼
        Provenance & Metadata Enrichment
 (source_path, format, parser, pages/sheets, order, timestamps)
```

## Structure-Aware Chunking (Stage 6)

> *"Chunking is not just splitting text. It defines the retrieval units the rest of the RAG system will work with."*

### Why Naive Fixed-Token Splitting Fails on Procurement Documents
- **Orphaned Clauses & Conditions**: Slicing contracts at arbitrary token thresholds (e.g. 500 tokens) severs clauses from their headings, leaving orphan phrases like *"30 days written notice"* without knowing if it refers to termination, breach cure, or invoicing.
- **Broken Tables & Matrices**: Fixed token cuts destroy markdown tables mid-row, stripping column headers and making numerical pricing/SLA rows uninterpretable during retrieval.
- **Lost Context**: Downstream LLMs hallucinate or fail when evidence chunks lack vendor, section hierarchy, or parent clause context.

### The Structure-Aware Approach
1. **Hierarchical Boundaries**: Groups headings, sections, clauses, and lists into self-contained units.
2. **Tabular Preservation**: Small tables remain standalone retrieval units; oversized tables are split along row boundaries with repeated markdown headers (`| Item | Price |` + `|---|---|`).
3. **Controlled Context Enrichment**: Chunks retain `section`, `parent_section`, `vendor`, `document_type`, and page bounds.
4. **Deterministic & Configurable**: Controlled via `ChunkingConfig` (`max_chunk_chars`, `min_chunk_chars`, `overlap_chars`, `table_repeat_headers`).

## Running the Web Interface

Launch the interactive engineering interface:

```powershell
streamlit run app_ui.py
```

## Setup

```powershell
# Create virtual environment (Windows)
python -m venv .venv

# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Activate virtual environment

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
.venv\Scripts\activate.bat
```

## Run tests

```powershell
pytest
```

## Project structure

```text
procurement-rag/
├── app/
│   ├── parsers/            # Multi-format parsers (PDF, DOCX, XLSX, CSV, Image, ZIP)
│   │   ├── base.py         # BaseParser interface & structured exception hierarchy
│   │   ├── router.py       # ParserRouter format registry & dispatcher
│   │   ├── pdf_parser.py   # LlamaParse PDF parser
│   │   ├── docx_parser.py  # DOCX sequential body element parser
│   │   ├── xlsx_parser.py  # Multi-sheet Excel spreadsheet parser
│   │   ├── csv_parser.py   # Encoding-detecting CSV parser
│   │   ├── image_parser.py # Image OCR parser
│   │   └── zip_parser.py   # Safe ZIP archive recursive parser
│   ├── ingestion.py        # Central ingestion pipeline entrypoint
│   ├── models.py           # Canonical Pydantic data models
│   ├── chunking.py         # Structure-aware document chunking
│   ├── embeddings.py       # Vector embeddings provider
│   ├── db.py               # PostgreSQL + pgvector persistence
│   ├── vector_store.py     # ChromaDB / Vector store fallback
│   ├── config.py           # Environment & settings configuration
│   └── logging_config.py   # Logging setup
├── tests/                  # Automated pytest test suites
├── data/
│   ├── raw/                # Source procurement documents
│   └── processed/          # Processed outputs
├── ui/                     # Streamlit engineering dashboard
├── app_ui.py               # Streamlit launch script
├── architecture.png        # System architecture diagram
├── requirements.txt        # Project dependencies
└── README.md
```

Copy `.env.example` to `.env` and adjust values as needed for local development.
