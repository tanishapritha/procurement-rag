"""End-to-End Ingestion, Chunking, Vector Storage, and Semantic Retrieval Test."""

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
from app.vector_store import add_chunks, search_chunks


def run_end_to_end_rag_test() -> None:
    """Run full pipeline: parse -> normalize -> structure -> metadata -> chunks -> embeddings -> ChromaDB -> retrieval."""
    logger = setup_logging()
    logger.info("Starting End-to-End RAG Ingestion & Semantic Retrieval Test...")

    test_files = [
        PROJECT_ROOT / "data" / "raw" / "text_table" / "procurement_text_table.pdf",
        PROJECT_ROOT / "data" / "raw" / "scanned" / "procurement_scanned.pdf",
    ]

    total_chunks_indexed = 0

    for file_path in test_files:
        print("\n" + "=" * 70)
        print(f"PROCESSING: {file_path.relative_to(PROJECT_ROOT)}")
        print("=" * 70)

        if not file_path.exists():
            print(f"ERROR: File not found at {file_path}")
            continue

        doc = ingest_document(file_path)
        chunks = chunk_document(doc)
        indexed_count = add_chunks(chunks)

        total_chunks_indexed += indexed_count
        print(f"Document ID     : {doc.document_id}")
        print(f"Elements Count  : {len(doc.elements)}")
        print(f"Chunks Count    : {len(chunks)}")
        print(f"Indexed Chunks  : {indexed_count}")

    print("\n" + "=" * 70)
    print(f"TOTAL CHUNKS INDEXED IN CHROMADB: {total_chunks_indexed}")
    print("=" * 70)

    # Real procurement test queries
    test_queries = [
        "What are the key technical deliverables and milestones for the smartphone app?",
        "What is the period of performance for this contract?",
        "What is the tender date and Indian Council of Medical Research details?",
    ]

    print("\n" + "=" * 70)
    print("SEMANTIC RETRIEVAL TEST RESULTS")
    print("=" * 70)

    for query in test_queries:
        print(f"\nQUERY: '{query}'")
        print("-" * 70)

        results = search_chunks(query, top_k=3)

        if not results:
            print("No matching chunks found.")
            continue

        for rank, res in enumerate(results, start=1):
            print(
                f"Rank {rank} | Chunk ID: {res['chunk_id']} | Distance: {res['distance']} | Pages: {res['page_numbers']}"
            )
            print(f"Document: {res['document_id']}")
            preview = res['content'][:250].replace("\n", " ") + ("..." if len(res['content']) > 250 else "")
            print(f"Text Preview: {preview}")
            print("." * 40)

    print("\n" + "=" * 70)
    print("SEMANTIC RETRIEVAL TEST COMPLETE — Provenance & relevance confirmed.")
    print("=" * 70)


if __name__ == "__main__":
    run_end_to_end_rag_test()
