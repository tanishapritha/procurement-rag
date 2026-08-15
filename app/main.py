"""Main application entrypoint for Procurement RAG ingestion."""

import sys
from pathlib import Path

from app.config import setup_logging
from app.ingestion import ingest_document


def main() -> None:
    """Ingest a procurement document provided via command line."""
    logger = setup_logging()

    if len(sys.argv) < 2:
        logger.error("Usage: python -m app.main <path_to_document>")
        sys.exit(1)

    file_path = Path(sys.argv[1])
    try:
        doc = ingest_document(file_path)
        print("\n" + "=" * 50)
        print("DOCUMENT INGESTION SUMMARY")
        print("=" * 50)
        print(f"Document ID   : {doc.document_id}")
        print(f"Filename      : {doc.filename}")
        print(f"File Type     : {doc.file_type}")
        print(f"Source Path   : {doc.source_path}")
        print(f"Page Count    : {doc.metadata.data.get('page_count')}")
        print(f"Total Elements: {len(doc.elements)}")
        print("=" * 50)
    except Exception as exc:
        logger.error(f"Ingestion failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
