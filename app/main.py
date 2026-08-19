"""Main application entrypoint for Procurement RAG ingestion."""

import sys
from pathlib import Path

from app.config import setup_logging
from app.db import init_db, save_chunks, save_document
from app.embeddings import embed_chunks
from app.ingestion import ingest_and_chunk_document


def main() -> None:
    """Ingest, chunk, embed, and store a procurement document provided via command line."""
    logger = setup_logging()

    if len(sys.argv) < 2:
        logger.error("Usage: python -m app.main <path_to_document>")
        sys.exit(1)

    file_path = Path(sys.argv[1])
    try:
        # Initialize PostgreSQL if available
        init_db()

        doc, chunks = ingest_and_chunk_document(file_path)
        logger.info(f"Generated {len(chunks)} structural chunks.")

        # Embed chunks
        embed_chunks(chunks)
        logger.info(f"Generated embeddings for {len(chunks)} chunks.")

        # Save to PostgreSQL
        try:
            save_document(doc)
            save_chunks(chunks)
            logger.info("Persisted document and chunks to PostgreSQL + pgvector.")
        except Exception as exc:
            logger.warning(f"Could not persist to PostgreSQL (offline): {exc}")

        print("\n" + "=" * 50)
        print("DOCUMENT INGESTION & CHUNKING SUMMARY")
        print("=" * 50)
        print(f"Document ID   : {doc.document_id}")
        print(f"Filename      : {doc.filename}")
        print(f"File Type     : {doc.file_type}")
        print(f"Source Path   : {doc.source_path}")
        print(f"Page Count    : {doc.metadata.data.get('page_count')}")
        print(f"Total Elements: {len(doc.elements)}")
        print(f"Total Chunks  : {len(chunks)}")
        print("=" * 50)
    except Exception as exc:
        logger.error(f"Ingestion failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
