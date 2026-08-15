"""Local persistent ChromaDB vector store and semantic retrieval for Procurement RAG."""

from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

from app.config import PROJECT_ROOT, get_logger
from app.models import Chunk

logger = get_logger(__name__)

DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
DEFAULT_COLLECTION_NAME = "procurement_chunks"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Lazy-loaded embedding function instance
_embedding_fn = None


def get_embedding_function():
    """Return cached SentenceTransformerEmbeddingFunction for all-MiniLM-L6-v2."""
    global _embedding_fn
    if _embedding_fn is None:
        _embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=DEFAULT_EMBEDDING_MODEL
        )
    return _embedding_fn


def get_vector_store(
    collection_name: str = DEFAULT_COLLECTION_NAME,
    persistent_dir: Path | str | None = None,
) -> Any:
    """Initialize or load a persistent ChromaDB collection."""
    path = Path(persistent_dir) if persistent_dir else DEFAULT_CHROMA_DIR
    path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(path))
    embedding_fn = get_embedding_function()

    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(
    chunks: list[Chunk],
    collection_name: str = DEFAULT_COLLECTION_NAME,
    persistent_dir: Path | str | None = None,
) -> int:
    """Store chunks and their metadata in ChromaDB."""
    if not chunks:
        return 0

    collection = get_vector_store(
        collection_name=collection_name, persistent_dir=persistent_dir
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for chunk in chunks:
        if not chunk.content or not chunk.content.strip():
            continue

        ids.append(chunk.chunk_id)
        documents.append(chunk.content)

        # Convert metadata fields to primitive types for ChromaDB compatibility
        meta: dict[str, Any] = {
            "document_id": chunk.document_id,
            "chunk_id": chunk.chunk_id,
            "char_count": chunk.char_count,
            "start_page": chunk.start_page if chunk.start_page is not None else -1,
            "end_page": chunk.end_page if chunk.end_page is not None else -1,
            "page_numbers": ",".join(str(p) for p in chunk.page_numbers),
            "element_ids": ",".join(chunk.element_ids),
            "element_types": ",".join(str(t) for t in chunk.element_types),
            "parser": chunk.metadata.get("parser", "llamaparse"),
            "source_path": chunk.metadata.get("source_path", ""),
        }
        metadatas.append(meta)

    if not ids:
        return 0

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    logger.info(f"Upserted {len(ids)} chunks into ChromaDB collection '{collection_name}'.")
    return len(ids)


def search_chunks(
    query: str,
    top_k: int = 5,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    persistent_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Perform semantic similarity search on ChromaDB for top-k relevant chunks."""
    clean_query = query.strip() if query else ""
    if not clean_query:
        return []

    collection = get_vector_store(
        collection_name=collection_name, persistent_dir=persistent_dir
    )

    if collection.count() == 0:
        return []

    # Bound top_k by current collection count
    n_results = min(top_k, collection.count())

    results = collection.query(
        query_texts=[clean_query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    retrieved: list[dict[str, Any]] = []

    if results and results.get("ids") and results["ids"][0]:
        ids = results["ids"][0]
        docs = results["documents"][0] if results.get("documents") else []
        metas = results["metadatas"][0] if results.get("metadatas") else []
        distances = results["distances"][0] if results.get("distances") else []

        for i in range(len(ids)):
            meta = metas[i] if i < len(metas) else {}
            raw_pages = meta.get("page_numbers", "")
            pages = (
                [int(p) for p in raw_pages.split(",") if p.isdigit()]
                if isinstance(raw_pages, str) and raw_pages
                else []
            )

            retrieved.append(
                {
                    "chunk_id": ids[i],
                    "document_id": meta.get("document_id", ""),
                    "distance": round(distances[i], 4) if i < len(distances) else None,
                    "page_numbers": pages,
                    "start_page": meta.get("start_page"),
                    "end_page": meta.get("end_page"),
                    "content": docs[i] if i < len(docs) else "",
                    "metadata": meta,
                }
            )

    return retrieved


def reset_vector_store(
    collection_name: str = DEFAULT_COLLECTION_NAME,
    persistent_dir: Path | str | None = None,
) -> None:
    """Clear ChromaDB collection contents."""
    path = Path(persistent_dir) if persistent_dir else DEFAULT_CHROMA_DIR
    if path.exists():
        client = chromadb.PersistentClient(path=str(path))
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
