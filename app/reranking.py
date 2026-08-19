"""Second-stage reranker for candidate refinement and precision scoring."""

import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from app.config import get_logger
from app.retrieval import RetrievalResult

logger = get_logger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankResult(BaseModel):
    """Structured reranked candidate with comparative scores and latency tracking."""

    result: RetrievalResult
    rerank_score: float
    initial_rank: int
    final_rank: int
    latency_ms: float
    model_name: str


class BaseReranker(ABC):
    """Abstract base class for second-stage rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 5,
    ) -> list[RerankResult]:
        """Rerank a set of candidate retrieval results against a query."""
        raise NotImplementedError


class CrossEncoderReranker(BaseReranker):
    """Cross-encoder reranker computing deep query-document interaction scores."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                logger.info(f"Loading CrossEncoder model '{self.model_name}'...")
                self._model = CrossEncoder(self.model_name)
            except Exception as exc:
                logger.warning(f"Could not load CrossEncoder '{self.model_name}': {exc}. Using semantic cross-scoring fallback.")
                self._model = "fallback"
        return self._model

    def _fallback_score(self, query: str, candidate_text: str) -> float:
        """Lightweight token overlap + exact match heuristic when CrossEncoder is offline."""
        q_tokens = set(query.lower().split())
        c_tokens = set(candidate_text.lower().split())
        if not q_tokens:
            return 0.0
        overlap = len(q_tokens.intersection(c_tokens)) / len(q_tokens)
        phrase_bonus = 0.3 if query.lower() in candidate_text.lower() else 0.0
        return round(min(1.0, overlap * 0.7 + phrase_bonus), 4)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 5,
    ) -> list[RerankResult]:
        if not candidates:
            return []

        clean_query = query.strip()
        if not clean_query:
            return [
                RerankResult(
                    result=c,
                    rerank_score=c.score,
                    initial_rank=c.rank,
                    final_rank=idx + 1,
                    latency_ms=0.0,
                    model_name=self.model_name,
                )
                for idx, c in enumerate(candidates[:top_k])
            ]

        t0 = time.perf_counter()
        model = self._get_model()

        scores: list[float] = []
        if model != "fallback":
            try:
                pairs = [[clean_query, c.content] for c in candidates]
                raw_scores = model.predict(pairs)
                # Normalize raw cross-encoder logits via sigmoid
                import numpy as np
                probs = 1.0 / (1.0 + np.exp(-np.array(raw_scores)))
                scores = [round(float(p), 4) for p in probs]
            except Exception as exc:
                logger.warning(f"Cross-encoder predict failed: {exc}. Falling back to heuristic.")
                scores = [self._fallback_score(clean_query, c.content) for c in candidates]
        else:
            scores = [self._fallback_score(clean_query, c.content) for c in candidates]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Pair candidate, score, initial rank
        scored_candidates = []
        for idx, (c, score) in enumerate(zip(candidates, scores)):
            scored_candidates.append({
                "candidate": c,
                "rerank_score": score,
                "initial_rank": c.rank or (idx + 1),
            })

        # Sort descending by reranker score
        scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

        reranked_results: list[RerankResult] = []
        for final_rank, item in enumerate(scored_candidates[:top_k], start=1):
            reranked_results.append(
                RerankResult(
                    result=item["candidate"],
                    rerank_score=item["rerank_score"],
                    initial_rank=item["initial_rank"],
                    final_rank=final_rank,
                    latency_ms=elapsed_ms,
                    model_name=self.model_name,
                )
            )

        return reranked_results


_default_reranker: BaseReranker | None = None


def get_default_reranker() -> BaseReranker:
    """Return singleton CrossEncoderReranker instance."""
    global _default_reranker
    if _default_reranker is None:
        _default_reranker = CrossEncoderReranker()
    return _default_reranker


def rerank_candidates(
    query: str,
    candidates: list[RetrievalResult],
    top_k: int = 5,
) -> list[RerankResult]:
    """Convenience helper to rerank a candidate set."""
    reranker = get_default_reranker()
    return reranker.rerank(query=query, candidates=candidates, top_k=top_k)
