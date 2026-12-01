"""Hybrid retriever combining OpenSearch vector and BM25 retrieval, RRF fusion, and Parent hydration."""

from __future__ import annotations

from collections import defaultdict
from typing import Literal, Sequence

from loguru import logger

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.ingestion.embedder import EmbeddingClient
from enterprise_rag.ingestion.opensearch import OpenSearchIndex
from enterprise_rag.ingestion.parent_store import ParentStore
from enterprise_rag.schemas import RetrievedChunk

RetrievalMode = Literal["dense", "bm25", "hybrid"]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    k: int = 60,
    top_n: int = 20,
    weights: Sequence[float] | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked candidate lists using Reciprocal Rank Fusion (RRF).

    Score(d) = sum_i w_i / (k + rank_i(d)), where rank_i(d) is 1-based.
    """
    if not ranked_lists:
        return []

    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("`weights` length must match `ranked_lists` length.")

    rrf_scores: dict[str, float] = defaultdict(float)
    best_candidate: dict[str, RetrievedChunk] = {}
    fusion_details: dict[str, dict[str, dict[str, float | int]]] = defaultdict(dict)

    for list_idx, candidates in enumerate(ranked_lists):
        weight = weights[list_idx]
        for rank, item in enumerate(candidates, start=1):
            rrf_scores[item.chunk_id] += weight / (k + rank)
            if item.chunk_id not in best_candidate:
                best_candidate[item.chunk_id] = item
            fusion_details[item.chunk_id][item.source] = {
                "rank": rank,
                "raw_score": round(item.score, 6),
            }

    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
    fused: list[RetrievedChunk] = []
    for cid in sorted_ids[:top_n]:
        base = best_candidate[cid]
        fused.append(
            base.model_copy(
                update={
                    "score": float(rrf_scores[cid]),
                    "source": "rrf",
                    "metadata": {
                        **base.metadata,
                        "fusion_details": fusion_details[cid],
                    },
                }
            )
        )
    return fused


class HybridRetriever:
    """Unified retriever supporting `dense`, `bm25`, and `hybrid` (RRF) modes with Parent hydration."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: EmbeddingClient | None = None,
        index: OpenSearchIndex | None = None,
        parent_store: ParentStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._embedder = embedder
        self.index = index or OpenSearchIndex(settings=self.settings)
        self.parent_store = parent_store or ParentStore(settings=self.settings)

    @property
    def embedder(self) -> EmbeddingClient:
        if self._embedder is None:
            self._embedder = EmbeddingClient(settings=self.settings)
        return self._embedder

    def hydrate_parents(
        self,
        chunks: Sequence[RetrievedChunk],
        *,
        deduplicate_parents: bool = True,
    ) -> list[RetrievedChunk]:
        """Attach ParentChunk content to retrieved ChildChunks (Small-to-Big)."""
        if not chunks:
            return []

        parent_map = self.parent_store.get_parents([c.parent_id for c in chunks])
        hydrated: list[RetrievedChunk] = []
        seen_parents: dict[str, int] = {}

        for chunk in chunks:
            parent = parent_map.get(chunk.parent_id)
            parent_text = parent.content if parent else chunk.child_content

            if deduplicate_parents and chunk.parent_id in seen_parents:
                existing_idx = seen_parents[chunk.parent_id]
                existing = hydrated[existing_idx]
                matched = list(existing.metadata.get("matched_child_ids", [existing.chunk_id]))
                if chunk.chunk_id not in matched:
                    matched.append(chunk.chunk_id)
                existing.metadata["matched_child_ids"] = matched
                continue

            enriched = chunk.model_copy(
                update={
                    "parent_content": parent_text,
                    "metadata": {
                        **chunk.metadata,
                        "matched_child_ids": [chunk.chunk_id],
                    },
                }
            )
            if deduplicate_parents:
                seen_parents[chunk.parent_id] = len(hydrated)
            hydrated.append(enriched)

        return hydrated

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int | None = None,
        doc_id: str | None = None,
        filename: str | None = None,
        has_table: bool | None = None,
        hydrate: bool = True,
        deduplicate_parents: bool = True,
    ) -> list[RetrievedChunk]:
        """Retrieve chunks, applying the hybrid output limit after parent hydration."""
        if not query.strip():
            return []

        for _ in range(3):
            epoch = self.parent_store.revision_epoch()
            candidates = self._search(
                query, mode=mode, top_k=top_k, doc_id=doc_id, filename=filename, has_table=has_table,
            )
            if hydrate:
                candidates = self.hydrate_parents(candidates, deduplicate_parents=deduplicate_parents)
            if epoch == self.parent_store.revision_epoch():
                return candidates[:top_k] if mode == "hybrid" and top_k is not None else candidates
        raise RuntimeError("Document revisions changed during retrieval. Retry the query.")

    def _search(
        self,
        query: str,
        *,
        mode: RetrievalMode,
        top_k: int | None,
        doc_id: str | None,
        filename: str | None,
        has_table: bool | None,
    ) -> list[RetrievedChunk]:
        excluded = self.parent_store.inactive_revisions()
        if mode == "dense":
            query_vec = self.embedder.embed_query(query)
            candidates = self.index.search(
                query_vec,
                top_k=top_k or self.settings.dense_top_k,
                doc_id=doc_id,
                filename=filename,
                has_table=has_table,
                excluded=excluded,
            )
        elif mode == "bm25":
            candidates = self.index.search(
                query,
                top_k=top_k or self.settings.bm25_top_k,
                doc_id=doc_id,
                filename=filename,
                has_table=has_table,
                excluded=excluded,
            )
        elif mode == "hybrid":
            query_vec = self.embedder.embed_query(query)
            dense_hits = self.index.search(
                query_vec,
                top_k=self.settings.dense_top_k,
                doc_id=doc_id,
                filename=filename,
                has_table=has_table,
                excluded=excluded,
            )
            bm25_hits = self.index.search(
                query,
                top_k=self.settings.bm25_top_k,
                doc_id=doc_id,
                filename=filename,
                has_table=has_table,
                excluded=excluded,
            )
            candidates = reciprocal_rank_fusion(
                [dense_hits, bm25_hits],
                k=self.settings.rrf_k,
                top_n=self.settings.rrf_top_n,
            )
            logger.debug(
                "Hybrid retrieval: dense={}, bm25={}, rrf_fused={}",
                len(dense_hits),
                len(bm25_hits),
                len(candidates),
            )
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        return candidates
