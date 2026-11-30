"""Async batch embedding client with concurrency control, retries, and dimension validation."""

from __future__ import annotations

import asyncio
from typing import Sequence

from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from enterprise_rag.config import Settings, get_settings

_RETRYABLE_ERRORS = (
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
)


class EmbeddingClient:
    """OpenAI-protocol batch embedding client for BGE-M3 / Qwen / OpenAI models."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: AsyncOpenAI | None = None,
        sync_client: OpenAI | None = None,
        max_concurrency: int = 4,
    ) -> None:
        self.settings = settings or get_settings()
        if client is None and sync_client is None and not self.settings.embedding_api_key:
            raise ValueError("EMBEDDING_API_KEY is empty. Please configure it in .env.")
        self._injected_async = client is not None
        self._client = client or AsyncOpenAI(
            api_key=self.settings.embedding_api_key,
            base_url=self.settings.embedding_base_url,
            timeout=60.0,
        )
        self._sync_client = sync_client or (
            None
            if self._injected_async
            else OpenAI(
                api_key=self.settings.embedding_api_key,
                base_url=self.settings.embedding_base_url,
                timeout=60.0,
            )
        )
        self._max_concurrency = max(1, max_concurrency)

    def _validate_and_extract(self, response, batch_len: int) -> list[list[float]]:
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors = [list(item.embedding) for item in ordered]
        if len(vectors) != batch_len:
            raise ValueError(
                f"Embedding count mismatch: sent {batch_len} texts, got {len(vectors)} vectors."
            )
        expected_dim = self.settings.embedding_dim
        for vec in vectors:
            if len(vec) != expected_dim:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {expected_dim}, got {len(vec)} "
                    f"for model '{self.settings.embedding_model}'."
                )
        return vectors

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        response = await self._client.embeddings.create(
            model=self.settings.embedding_model,
            input=batch,
        )
        return self._validate_and_extract(response, len(batch))

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _embed_batch_sync(self, batch: list[str]) -> list[list[float]]:
        assert self._sync_client is not None
        response = self._sync_client.embeddings.create(
            model=self.settings.embedding_model,
            input=batch,
        )
        return self._validate_and_extract(response, len(batch))

    async def aembed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts concurrently in bounded batches."""
        if not texts:
            return []

        batch_size = self.settings.embedding_batch_size
        batches = [list(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def run_batch(idx: int, batch: list[str]) -> tuple[int, list[list[float]]]:
            async with semaphore:
                logger.debug("Embedding batch {}/{} (size={})", idx + 1, len(batches), len(batch))
                return idx, await self._embed_batch(batch)

        results = await asyncio.gather(*(run_batch(i, b) for i, b in enumerate(batches)))
        results.sort(key=lambda pair: pair[0])

        all_vectors: list[list[float]] = []
        for _, batch_vectors in results:
            all_vectors.extend(batch_vectors)
        return all_vectors

    async def aembed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        vectors = await self.aembed_texts([query])
        return vectors[0]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Synchronous batch embedding using the sync client (safe across repeated calls)."""
        if not texts:
            return []
        if self._sync_client is None:
            return asyncio.run(self.aembed_texts(texts))

        batch_size = self.settings.embedding_batch_size
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            all_vectors.extend(self._embed_batch_sync(batch))
        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """Synchronous single-query embedding."""
        return self.embed_texts([query])[0]
