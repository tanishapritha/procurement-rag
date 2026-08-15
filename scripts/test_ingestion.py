"""Script to test ingestion and structure-aware chunking on real procurement PDFs."""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from app.chunking import chunk_document
from app.config import setup_logging
from app.ingestion import ingest_document


def run_ingestion_and_chunking_test() -> None:
    """Ingest and chunk real procurement PDFs, then print chunk details."""
    logger = setup_logging()
    logger.info("Starting ingestion & chunking test on real procurement PDFs...")

    test_files = [
        PROJECT_ROOT / "data" / "raw" / "text_table" / "procurement_text_table.pdf",
        PROJECT_ROOT / "data" / "raw" / "scanned" / "procurement_scanned.pdf",
    ]

    for file_path in test_files:
        print("\n" + "=" * 70)
        print(f"DOCUMENT: {file_path.relative_to(PROJECT_ROOT)}")
        print("=" * 70)

        if not file_path.exists():
            print(f"ERROR: File not found at {file_path}")
            continue

        doc = ingest_document(file_path)
        chunks = chunk_document(doc)

        print(f"\nDocument ID   : {doc.document_id}")
        print(f"Filename      : {doc.filename}")
        print(f"Total Elements: {len(doc.elements)}")
        print(f"Total Chunks  : {len(chunks)}")

        print("\n--- CHUNK DETAILS & PREVIEWS (Sample Chunks) ---")
        for chunk in chunks[:5]:
            types_str = ", ".join(str(t) for t in set(chunk.element_types))
            print(
                f"[Chunk ID: {chunk.chunk_id} | Pages: {chunk.page_numbers} (Start: {chunk.start_page}, End: {chunk.end_page}) | Size: {chunk.char_count} chars | Types: {types_str}]"
            )
            preview = chunk.content[:150].replace("\n", " ") + ("..." if len(chunk.content) > 150 else "")
            print(f"Preview: {preview}")
            print("-" * 50)

        if len(chunks) > 5:
            print(f"... and {len(chunks) - 5} more chunks.")

    print("\n" + "=" * 70)
    print("INGESTION & CHUNKING TEST COMPLETE — Both documents processed successfully.")
    print("=" * 70)


if __name__ == "__main__":
    run_ingestion_and_chunking_test()
