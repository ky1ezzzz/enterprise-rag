"""Cross-Encoder reranker supporting SiliconFlow / Cohere-compatible `/rerank` APIs."""

from __future__ import annotations

from typing import Any, Sequence

import httpx
from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.schemas import RetrievedChunk


class _RetryableHTTPError(Exception):
    """Transient HTTP error eligible for retry."""


class CrossEncoderReranker:
    """Reranks retrieved candidate chunks using a Cross-Encoder model (e.g. bge-reranker-v2-m3)."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        fallback_on_error: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self._transport = transport
        self._async_transport = async_transport
        self.fallback_on_error = fallback_on_error

    def _headers(self) -> dict[str, str]:
        if not self.settings.rerank_api_key:
            raise ValueError("RERANK_API_KEY is empty. Please configure it in .env.")
        return {
            "Authorization": f"Bearer {self.settings.rerank_api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> dict[str, Any]:
        return {
            "model": self.settings.rerank_model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
            "return_documents": False,
        }

    @staticmethod
    def _apply_rerank_results(
        candidates: Sequence[RetrievedChunk],
        results: list[dict[str, Any]],
        top_n: int,
    ) -> list[RetrievedChunk]:
        reranked: list[RetrievedChunk] = []
        for item in results[:top_n]:
            idx = int(item["index"])
            if idx < 0 or idx >= len(candidates):
                continue
            base = candidates[idx]
            score = float(item["relevance_score"])
            reranked.append(
                base.model_copy(
                    update={
                        "score": score,
                        "source": "rerank",
                        "metadata": {
                            **base.metadata,
                            "pre_rerank_score": base.score,
                            "pre_rerank_source": base.source,
                        },
                    }
                )
            )
        return reranked

    @retry(
        retry=retry_if_exception_type((_RetryableHTTPError, httpx.TimeoutException, httpx.ConnectError)),
        wait=wait_exponential(multiplier=1, min=1, max=15),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _post_sync(self, payload: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(timeout=30.0, transport=self._transport) as client:
            resp = client.post(
                self.settings.rerank_base_url,
                headers=self._headers(),
                json=payload,
            )
        if resp.status_code == 429 or resp.status_code >= 500:
            raise _RetryableHTTPError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        return resp.json()

    @retry(
        retry=retry_if_exception_type((_RetryableHTTPError, httpx.TimeoutException, httpx.ConnectError)),
        wait=wait_exponential(multiplier=1, min=1, max=15),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _post_async(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=30.0, transport=self._async_transport) as client:
            resp = await client.post(
                self.settings.rerank_base_url,
                headers=self._headers(),
                json=payload,
            )
        if resp.status_code == 429 or resp.status_code >= 500:
            raise _RetryableHTTPError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        return resp.json()

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_n: int | None = None,
        score_on: str = "child",
    ) -> list[RetrievedChunk]:
        """Synchronously rerank retrieved chunks via Cross-Encoder API."""
        if not candidates:
            return []
        limit = top_n or self.settings.rerank_top_n
        documents = [
            (c.parent_content if score_on == "parent" and c.parent_content else c.child_content)
            for c in candidates
        ]
        payload = self._build_payload(query, documents, limit)

        try:
            data = self._post_sync(payload)
            return self._apply_rerank_results(candidates, data.get("results", []), limit)
        except Exception as exc:
            if not self.fallback_on_error:
                raise
            logger.warning("Reranker failed ({}); falling back to pre-rerank order.", exc)
            return list(candidates[:limit])

    async def arerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_n: int | None = None,
        score_on: str = "child",
    ) -> list[RetrievedChunk]:
        """Asynchronously rerank retrieved chunks via Cross-Encoder API."""
        if not candidates:
            return []
        limit = top_n or self.settings.rerank_top_n
        documents = [
            (c.parent_content if score_on == "parent" and c.parent_content else c.child_content)
            for c in candidates
        ]
        payload = self._build_payload(query, documents, limit)

        try:
            data = await self._post_async(payload)
            return self._apply_rerank_results(candidates, data.get("results", []), limit)
        except Exception as exc:
            if not self.fallback_on_error:
                raise
            logger.warning("Async reranker failed ({}); falling back to pre-rerank order.", exc)
            return list(candidates[:limit])
