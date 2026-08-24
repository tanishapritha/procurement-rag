"""Retrieval engineering and hybrid search (Dense + Lexical BM25 + RRF Fusion)."""

import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from app.config import get_logger
from app.vector_store import get_vector_store

logger = get_logger(__name__)


class RetrievalMethod(StrEnum):
    """Retrieval method used to produce a candidate."""

    DENSE = "dense"
    LEXICAL = "lexical"
    HYBRID = "hybrid"


class RetrievalResult(BaseModel):
    """Structured retrieval candidate retaining full source provenance and scores."""

    chunk_id: str
    content: str
    vendor: str | None = None
    document_id: str
    document: str | None = None
    section: str | None = None
    page_numbers: list[int] = Field(default_factory=list)
    start_page: int | None = None
    end_page: int | None = None
    score: float = 0.0
    distance: float | None = None
    rank: int = 0
    retrieval_method: RetrievalMethod = RetrievalMethod.DENSE
    provenance: dict[str, Any] = Field(default_factory=dict)


class RetrievalFilter(BaseModel):
    """Metadata filters for targeted retrieval."""

    vendor: str | None = None
    document_id: str | None = None
    document_type: str | None = None
    section: str | None = None
    min_score: float | None = None


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text preserving numbers, contract IDs, and procurement terminology."""
    if not text:
        return []
    # Match alphanumeric tokens, clauses (e.g. 12.1, F.3), and hyphenated terms
    tokens = re.findall(r"\b[a-zA-Z0-9_\.\#\-\/]+\b", text.lower())
    return [t for t in tokens if len(t) > 1 or t.isdigit()]


class DenseRetriever:
    """Vector similarity retriever over ChromaDB using sentence-transformers."""

    def __init__(self, collection_name: str | None = None) -> None:
        self.collection_name = collection_name

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: RetrievalFilter | None = None,
        access_scope: Any | None = None,
    ) -> list[RetrievalResult]:
        clean_query = query.strip() if query else ""
        if not clean_query:
            return []

        # Integrate AccessScope into RetrievalFilter
        if access_scope is not None:
            from app.security.access import apply_access_scope_to_filter
            filters = apply_access_scope_to_filter(access_scope, filters)

        collection = (
            get_vector_store(collection_name=self.collection_name)
            if self.collection_name
            else get_vector_store()
        )

        total_count = collection.count()
        if total_count == 0:
            return []

        n_results = min(max(top_k * 2, top_k), total_count)

        # Build ChromaDB metadata where-filter if specified
        where_clause: dict[str, Any] | None = None
        if filters:
            conditions: list[dict[str, Any]] = []
            if filters.document_id:
                conditions.append({"document_id": {"$eq": filters.document_id}})
            if filters.vendor:
                conditions.append({"vendor": {"$eq": filters.vendor}})

            if len(conditions) == 1:
                where_clause = conditions[0]
            elif len(conditions) > 1:
                where_clause = {"$and": conditions}

        try:
            results = collection.query(
                query_texts=[clean_query],
                n_results=n_results,
                where=where_clause if where_clause else None,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.error(f"ChromaDB query failed: {exc}")
            return []

        retrieved: list[RetrievalResult] = []
        if results and results.get("ids") and results["ids"][0]:
            ids = results["ids"][0]
            docs = results["documents"][0] if results.get("documents") else []
            metas = results["metadatas"][0] if results.get("metadatas") else []
            distances = results["distances"][0] if results.get("distances") else []

            rank = 1
            for i in range(len(ids)):
                meta = metas[i] if i < len(metas) else {}
                content = docs[i] if i < len(docs) else ""
                dist = float(distances[i]) if i < len(distances) and distances[i] is not None else 1.0

                # Convert cosine distance into similarity score (in range 0 to 1)
                sim_score = max(0.0, min(1.0, 1.0 - dist))

                # Extract page numbers
                raw_pages = meta.get("page_numbers", "")
                pages = [int(p) for p in str(raw_pages).split(",") if p.isdigit()]

                doc_id = meta.get("document_id", "")
                vendor = meta.get("vendor") or (doc_id.split("_")[0].title() if "_" in doc_id else None)
                section = meta.get("section") or meta.get("primary_element_type")

                # Scope verification
                if access_scope is not None:
                    from app.security.access import is_chunk_in_scope
                    if not is_chunk_in_scope(meta, access_scope):
                        continue

                # Apply post-filtering for text-based section filter
                if filters and filters.section and filters.section.lower() not in (section or "").lower():
                    continue

                if filters and filters.min_score is not None and sim_score < filters.min_score:
                    continue

                retrieved.append(
                    RetrievalResult(
                        chunk_id=ids[i],
                        content=content,
                        vendor=vendor,
                        document_id=doc_id,
                        document=doc_id,
                        section=section,
                        page_numbers=pages,
                        start_page=meta.get("start_page") if meta.get("start_page", -1) != -1 else (pages[0] if pages else None),
                        end_page=meta.get("end_page") if meta.get("end_page", -1) != -1 else (pages[-1] if pages else None),
                        score=round(sim_score, 4),
                        distance=round(dist, 4),
                        rank=rank,
                        retrieval_method=RetrievalMethod.DENSE,
                        provenance={
                            "parser": meta.get("parser", "llamaparse"),
                            "source_path": meta.get("source_path", ""),
                            "element_count": meta.get("element_count", "1"),
                        },
                    )
                )
                rank += 1
                if len(retrieved) >= top_k:
                    break

        return retrieved


class LexicalRetriever:
    """BM25 lexical search retriever for exact procurement terms, clauses, and values."""

    def __init__(self, collection_name: str | None = None) -> None:
        self.collection_name = collection_name
        self._bm25 = None
        self._corpus_chunk_ids: list[str] = []
        self._corpus_docs: list[str] = []
        self._corpus_metas: list[dict[str, Any]] = []

    def _build_index_if_needed(self) -> bool:
        """Fetch all chunks from vector store and build in-memory BM25 index."""
        collection = (
            get_vector_store(collection_name=self.collection_name)
            if self.collection_name
            else get_vector_store()
        )
        total_count = collection.count()
        if total_count == 0:
            return False

        if self._bm25 is not None and len(self._corpus_chunk_ids) == total_count:
            return True

        try:
            records = collection.get(include=["documents", "metadatas"])
            self._corpus_chunk_ids = records.get("ids", [])
            self._corpus_docs = records.get("documents", [])
            self._corpus_metas = records.get("metadatas", [])

            tokenized_corpus = [tokenize_for_bm25(doc) for doc in self._corpus_docs]

            try:
                from rank_bm25 import BM25Okapi
                self._bm25 = BM25Okapi(tokenized_corpus)
            except Exception as exc:
                logger.warning(f"Could not initialize BM25Okapi: {exc}")
                return False

            return True
        except Exception as exc:
            logger.error(f"Failed to build BM25 lexical index: {exc}")
            return False

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: RetrievalFilter | None = None,
        access_scope: Any | None = None,
    ) -> list[RetrievalResult]:
        clean_query = query.strip() if query else ""
        if not clean_query:
            return []

        if access_scope is not None:
            from app.security.access import apply_access_scope_to_filter
            filters = apply_access_scope_to_filter(access_scope, filters)

        if not self._build_index_if_needed() or self._bm25 is None:
            return []

        query_tokens = tokenize_for_bm25(clean_query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        max_score = max(scores) if len(scores) > 0 and max(scores) > 0 else 1.0

        # Rank documents by score
        indexed_scores = [(idx, float(score)) for idx, score in enumerate(scores) if score > 0]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        retrieved: list[RetrievalResult] = []
        rank = 1

        for idx, raw_score in indexed_scores:
            meta = self._corpus_metas[idx] if idx < len(self._corpus_metas) else {}
            chunk_id = self._corpus_chunk_ids[idx]
            content = self._corpus_docs[idx]

            doc_id = meta.get("document_id", "")
            vendor = meta.get("vendor") or (doc_id.split("_")[0].title() if "_" in doc_id else None)
            section = meta.get("section") or meta.get("primary_element_type")

            # Apply AccessScope
            if access_scope is not None:
                from app.security.access import is_chunk_in_scope
                if not is_chunk_in_scope(meta, access_scope):
                    continue

            # Apply filters
            if filters:
                if filters.document_id and doc_id != filters.document_id:
                    continue
                if filters.vendor and vendor != filters.vendor:
                    continue
                if filters.section and filters.section.lower() not in (section or "").lower():
                    continue

            norm_score = round(raw_score / max_score, 4) if max_score > 0 else 0.0
            if filters and filters.min_score is not None and norm_score < filters.min_score:
                continue

            raw_pages = meta.get("page_numbers", "")
            pages = [int(p) for p in str(raw_pages).split(",") if p.isdigit()]

            retrieved.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    content=content,
                    vendor=vendor,
                    document_id=doc_id,
                    document=doc_id,
                    section=section,
                    page_numbers=pages,
                    start_page=meta.get("start_page") if meta.get("start_page", -1) != -1 else (pages[0] if pages else None),
                    end_page=meta.get("end_page") if meta.get("end_page", -1) != -1 else (pages[-1] if pages else None),
                    score=norm_score,
                    distance=None,
                    rank=rank,
                    retrieval_method=RetrievalMethod.LEXICAL,
                    provenance={
                        "raw_bm25_score": round(raw_score, 4),
                        "parser": meta.get("parser", "llamaparse"),
                        "source_path": meta.get("source_path", ""),
                    },
                )
            )
            rank += 1
            if len(retrieved) >= top_k:
                break

        return retrieved


class HybridRetriever:
    """Hybrid search combining Dense vector retrieval + BM25 Lexical retrieval via Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense_retriever: DenseRetriever | None = None,
        lexical_retriever: LexicalRetriever | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.dense_retriever = dense_retriever or DenseRetriever()
        self.lexical_retriever = lexical_retriever or LexicalRetriever()
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: RetrievalFilter | None = None,
        access_scope: Any | None = None,
        dense_weight: float = 0.5,
        lexical_weight: float = 0.5,
    ) -> list[RetrievalResult]:
        """Execute hybrid search using Reciprocal Rank Fusion (RRF)."""
        candidate_k = max(top_k * 2, 20)

        dense_results = self.dense_retriever.retrieve(
            query, top_k=candidate_k, filters=filters, access_scope=access_scope
        )
        lexical_results = self.lexical_retriever.retrieve(
            query, top_k=candidate_k, filters=filters, access_scope=access_scope
        )

        if not dense_results and not lexical_results:
            return []
        if not dense_results:
            return lexical_results[:top_k]
        if not lexical_results:
            return dense_results[:top_k]

        # RRF Fusion: score(d) = sum( weight / (k + rank) )
        chunk_map: dict[str, RetrievalResult] = {}
        rrf_scores: dict[str, float] = {}
        method_contributions: dict[str, list[str]] = {}
        score_details: dict[str, dict[str, Any]] = {}

        for r in dense_results:
            chunk_map[r.chunk_id] = r
            rrf_score = dense_weight / (self.rrf_k + r.rank)
            rrf_scores[r.chunk_id] = rrf_scores.get(r.chunk_id, 0.0) + rrf_score
            method_contributions.setdefault(r.chunk_id, []).append("dense")
            score_details.setdefault(r.chunk_id, {})["dense"] = {
                "rank": r.rank,
                "score": r.score,
                "distance": r.distance,
            }

        for r in lexical_results:
            if r.chunk_id not in chunk_map:
                chunk_map[r.chunk_id] = r
            rrf_score = lexical_weight / (self.rrf_k + r.rank)
            rrf_scores[r.chunk_id] = rrf_scores.get(r.chunk_id, 0.0) + rrf_score
            method_contributions.setdefault(r.chunk_id, []).append("lexical")
            score_details.setdefault(r.chunk_id, {})["lexical"] = {
                "rank": r.rank,
                "score": r.score,
            }

        # Sort by merged RRF score
        sorted_chunk_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0

        hybrid_results: list[RetrievalResult] = []
        for rank, cid in enumerate(sorted_chunk_ids[:top_k], start=1):
            base_item = chunk_map[cid]
            norm_rrf = round(rrf_scores[cid] / max_rrf, 4) if max_rrf > 0 else 0.0
            contrib = method_contributions.get(cid, [])

            method_tag = RetrievalMethod.HYBRID if len(contrib) > 1 else (
                RetrievalMethod.DENSE if "dense" in contrib else RetrievalMethod.LEXICAL
            )

            hybrid_results.append(
                RetrievalResult(
                    chunk_id=base_item.chunk_id,
                    content=base_item.content,
                    vendor=base_item.vendor,
                    document_id=base_item.document_id,
                    document=base_item.document,
                    section=base_item.section,
                    page_numbers=base_item.page_numbers,
                    start_page=base_item.start_page,
                    end_page=base_item.end_page,
                    score=norm_rrf,
                    distance=base_item.distance,
                    rank=rank,
                    retrieval_method=method_tag,
                    provenance={
                        **base_item.provenance,
                        "contributing_methods": contrib,
                        "rrf_raw_score": round(rrf_scores[cid], 6),
                        "score_details": score_details.get(cid, {}),
                    },
                )
            )

        return hybrid_results


def search_hybrid(
    query: str,
    top_k: int = 5,
    filters: RetrievalFilter | None = None,
    access_scope: Any | None = None,
) -> list[RetrievalResult]:
    """Convenience helper to run hybrid search."""
    retriever = HybridRetriever()
    return retriever.retrieve(query=query, top_k=top_k, filters=filters, access_scope=access_scope)
