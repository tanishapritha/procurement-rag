"""Unit tests for embedding layer validation and idempotency."""

from unittest.mock import MagicMock

import pytest

from app.embeddings import (
    BaseEmbeddingProvider,
    DimensionMismatchError,
    EmbeddingError,
    SentenceTransformerEmbeddingProvider,
    embed_chunks,
)
from app.models import Chunk, ElementType


class MockEmbeddingProvider(BaseEmbeddingProvider):
    """Mock provider returning fixed dimension vectors."""

    def __init__(self, dimension: int = 4) -> None:
        self._dim = dimension

    @property
    def model_name(self) -> str:
        return "mock-embedder"

    @property
    def model_version(self) -> str:
        return "v1"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * self._dim for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1] * self._dim


def test_embed_chunks_idempotency():
    """Verify that embed_chunks only embeds chunks when missing or outdated."""
    provider = MockEmbeddingProvider(dimension=4)

    chunk1 = Chunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        content="This is first procurement text.",
        char_count=31,
    )
    chunk2 = Chunk(
        chunk_id="chunk-2",
        document_id="doc-1",
        content="Already embedded chunk.",
        char_count=23,
        embedding=[0.9, 0.9, 0.9, 0.9],
        embedding_model="mock-embedder",
        embedding_version="v1",
    )

    chunks = [chunk1, chunk2]
    result = embed_chunks(chunks, provider=provider)

    assert result[0].embedding == [0.1, 0.1, 0.1, 0.1]
    assert result[0].embedding_model == "mock-embedder"
    # chunk2 should retain its previous embedding since model/version match
    assert result[1].embedding == [0.9, 0.9, 0.9, 0.9]


def test_embedding_empty_query():
    """Verify that embedding an empty query raises an error."""
    provider = SentenceTransformerEmbeddingProvider()
    with pytest.raises(EmbeddingError):
        provider.embed_query("   ")
