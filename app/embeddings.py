"""Embedding abstraction layer with batching, validation, and idempotency."""

from abc import ABC, abstractmethod
from typing import Any

from app.config import get_logger, get_settings
from app.models import Chunk

logger = get_logger(__name__)


class EmbeddingError(Exception):
    """Base exception for embedding operations."""


class DimensionMismatchError(EmbeddingError):
    """Raised when generated vector dimension differs from expected model dimension."""


class BaseEmbeddingProvider(ABC):
    """Abstract interface for all embedding providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name/identifier of the embedding model."""
        raise NotImplementedError

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Version string of the embedding model."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Output embedding vector dimension."""
        raise NotImplementedError

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Compute embeddings for a batch of document texts."""
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Compute embedding for a single search query."""
        raise NotImplementedError


class SentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    """Local embedding provider using sentence-transformers."""

    def __init__(
        self,
        model_name: str | None = None,
        expected_dimension: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        settings = get_settings()
        self._model_name = model_name or settings.embedding_model_name
        self._expected_dim = expected_dimension or settings.embedding_dimension
        self._batch_size = batch_size or settings.embedding_batch_size
        self._model_version = "v1"
        self._model = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading SentenceTransformer model '{self._model_name}'...")
            self._model = SentenceTransformer(self._model_name)
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def dimension(self) -> int:
        return self._expected_dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        model = self._get_model()
        try:
            # Batch embedding
            embeddings = model.encode(
                texts,
                batch_size=self._batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            results = [e.tolist() for e in embeddings]

            # Validate dimensions
            for idx, vec in enumerate(results):
                if len(vec) != self._expected_dim:
                    raise DimensionMismatchError(
                        f"Expected embedding dimension {self._expected_dim}, but got {len(vec)} for item {idx}."
                    )

            return results
        except Exception as exc:
            if isinstance(exc, DimensionMismatchError):
                raise
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        clean_text = text.strip()
        if not clean_text:
            raise EmbeddingError("Cannot embed empty query.")

        vectors = self.embed_documents([clean_text])
        return vectors[0]


def embed_chunks(
    chunks: list[Chunk],
    provider: BaseEmbeddingProvider | None = None,
    force_recompute: bool = False,
) -> list[Chunk]:
    """Embed chunks idempotently without recomputing existing embeddings."""
    if not chunks:
        return []

    if provider is None:
        provider = get_default_embedding_provider()

    # Identify chunks needing embedding
    to_embed_indices: list[int] = []
    to_embed_texts: list[str] = []

    for idx, chunk in enumerate(chunks):
        needs_embed = (
            force_recompute
            or chunk.embedding is None
            or chunk.embedding_model != provider.model_name
            or chunk.embedding_version != provider.model_version
        )
        if needs_embed and chunk.content and chunk.content.strip():
            to_embed_indices.append(idx)
            to_embed_texts.append(chunk.content)

    if to_embed_texts:
        vectors = provider.embed_documents(to_embed_texts)
        for i, vec in zip(to_embed_indices, vectors):
            chunks[i].embedding = vec
            chunks[i].embedding_model = provider.model_name
            chunks[i].embedding_version = provider.model_version

    return chunks


_default_provider: BaseEmbeddingProvider | None = None


def get_default_embedding_provider() -> BaseEmbeddingProvider:
    """Return singleton BaseEmbeddingProvider instance."""
    global _default_provider
    if _default_provider is None:
        _default_provider = SentenceTransformerEmbeddingProvider()
    return _default_provider
