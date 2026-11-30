"""Grounded LLM generation with source citations and unified RAG orchestration."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal, Sequence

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
from enterprise_rag.retrieval.hybrid import HybridRetriever
from enterprise_rag.retrieval.reranker import CrossEncoderReranker
from enterprise_rag.schemas import AnswerResponse, Citation, RetrievedChunk

RetrievalStrategy = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]

_RETRYABLE_ERRORS = (
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
)

SYSTEM_PROMPT = """你是一个严谨的企业知识库问答助手。请严格遵循以下准则：
1. 仅根据下方 <context> 中提供的参考资料回答用户问题，禁止编造资料中未提及的事实、数据或结论。
2. 如果参考资料不足以完整回答问题，请明确指出“知识库中未找到相关信息”或说明缺失部分。
3. 在关键论点或数据后使用方括号角标标注引用来源，例如 [1]、[2]，编号必须与参考资料中的 [来源 N] 严格一致。
4. 回答应当条理清晰、重点突出，优先使用结构化列表或对比说明。"""


def format_context_blocks(chunks: Sequence[RetrievedChunk]) -> tuple[str, list[str]]:
    """Format retrieved chunks into numbered prompt context blocks and raw context strings."""
    blocks: list[str] = []
    raw_contexts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        heading = " > ".join(chunk.heading_path) if chunk.heading_path else "正文"
        body = (chunk.parent_content or chunk.child_content).strip()
        raw_contexts.append(body)
        blocks.append(f"[来源 {idx}] 文件: {chunk.filename} | 章节: {heading}\n{body}")
    return "\n\n---\n\n".join(blocks), raw_contexts


def build_citations(chunks: Sequence[RetrievedChunk], excerpt_chars: int = 180) -> list[Citation]:
    """Build structured Citation objects from retrieved chunks."""
    citations: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        text = (chunk.child_content or chunk.parent_content).strip().replace("\n", " ")
        excerpt = text[:excerpt_chars] + ("..." if len(text) > excerpt_chars else "")
        citations.append(
            Citation(
                index=idx,
                filename=chunk.filename,
                heading_path=list(chunk.heading_path),
                chunk_id=chunk.chunk_id,
                parent_id=chunk.parent_id,
                score=round(float(chunk.score), 6),
                excerpt=excerpt,
            )
        )
    return citations


class RAGGenerator:
    """OpenAI-compatible LLM generator enforcing grounded citations."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        sync_client: OpenAI | None = None,
        async_client: AsyncOpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if sync_client is None and async_client is None and not self.settings.llm_api_key:
            raise ValueError("LLM_API_KEY is empty. Please configure it in .env.")
        self._sync_client = sync_client or (
            None
            if async_client is not None
            else OpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=90.0,
            )
        )
        self._async_client = async_client or AsyncOpenAI(
            api_key=self.settings.llm_api_key or "dummy",
            base_url=self.settings.llm_base_url,
            timeout=90.0,
        )

    @staticmethod
    def _build_messages(query: str, context_block: str) -> list[dict[str, str]]:
        user_content = (
            f"<context>\n{context_block}\n</context>\n\n"
            f"用户问题：{query}\n\n"
            "请基于以上参考资料给出准确回答，并附带 [来源 N] 对应的角标引用。"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _chat_sync(self, messages: list[dict[str, str]]) -> str:
        assert self._sync_client is not None
        resp = self._sync_client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            messages=messages,
        )
        return (resp.choices[0].message.content or "").strip()

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_ERRORS),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _chat_async(self, messages: list[dict[str, str]]) -> str:
        resp = await self._async_client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            messages=messages,
        )
        return (resp.choices[0].message.content or "").strip()

    def generate(self, query: str, chunks: Sequence[RetrievedChunk]) -> AnswerResponse:
        """Synchronously generate a grounded AnswerResponse with citations."""
        if not chunks:
            return AnswerResponse(
                query=query,
                answer="知识库中未检索到与该问题相关的参考资料，无法基于文档作答。",
                citations=[],
                retrieved_contexts=[],
            )
        context_block, raw_contexts = format_context_blocks(chunks)
        answer = self._chat_sync(self._build_messages(query, context_block))
        return AnswerResponse(
            query=query,
            answer=answer,
            citations=build_citations(chunks),
            retrieved_contexts=raw_contexts,
        )

    async def agenerate(self, query: str, chunks: Sequence[RetrievedChunk]) -> AnswerResponse:
        """Asynchronously generate a grounded AnswerResponse with citations."""
        if not chunks:
            return AnswerResponse(
                query=query,
                answer="知识库中未检索到与该问题相关的参考资料，无法基于文档作答。",
                citations=[],
                retrieved_contexts=[],
            )
        context_block, raw_contexts = format_context_blocks(chunks)
        answer = await self._chat_async(self._build_messages(query, context_block))
        return AnswerResponse(
            query=query,
            answer=answer,
            citations=build_citations(chunks),
            retrieved_contexts=raw_contexts,
        )

    async def astream(self, query: str, chunks: Sequence[RetrievedChunk]) -> AsyncIterator[str]:
        """Stream answer tokens asynchronously for SSE endpoints."""
        if not chunks:
            yield "知识库中未检索到与该问题相关的参考资料，无法基于文档作答。"
            return
        context_block, _ = format_context_blocks(chunks)
        stream = await self._async_client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            messages=self._build_messages(query, context_block),
            stream=True,
        )
        async for event in stream:
            if not event.choices:
                continue
            delta = event.choices[0].delta.content
            if delta:
                yield delta


class RAGService:
    """High-level RAG pipeline orchestrating Retrieval -> Rerank -> Parent Hydration -> Generation."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        retriever: HybridRetriever | None = None,
        reranker: CrossEncoderReranker | None = None,
        generator: RAGGenerator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or HybridRetriever(settings=self.settings)
        self.reranker = reranker or CrossEncoderReranker(settings=self.settings)
        self.generator = generator or RAGGenerator(settings=self.settings)

    def retrieve(
        self,
        query: str,
        *,
        strategy: RetrievalStrategy = "hybrid_rerank",
        top_k: int | None = None,
        doc_id: str | None = None,
        filename: str | None = None,
        has_table: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Execute one of the four retrieval strategies and return parent-hydrated chunks."""
        final_k = top_k or self.settings.rerank_top_n

        if strategy in ("dense", "bm25", "hybrid"):
            return self.retriever.retrieve(
                query,
                mode=strategy,
                top_k=final_k,
                doc_id=doc_id,
                filename=filename,
                has_table=has_table,
                hydrate=True,
                deduplicate_parents=True,
            )

        if strategy == "hybrid_rerank":
            # Stage 1: coarse hybrid recall over fine-grained ChildChunks (default top 20)
            coarse_candidates = self.retriever.retrieve(
                query,
                mode="hybrid",
                doc_id=doc_id,
                filename=filename,
                has_table=has_table,
                hydrate=False,
            )
            # Keep the ranked child pool so siblings do not consume the final parent budget.
            reranked_children = self.reranker.rerank(
                query,
                coarse_candidates,
                top_n=len(coarse_candidates),
                score_on="child",
            )
            hydrated = self.retriever.hydrate_parents(
                reranked_children,
                deduplicate_parents=True,
            )[:final_k]
            logger.debug(
                "RAGService[hybrid_rerank]: coarse={} -> reranked={} -> hydrated_parents={}",
                len(coarse_candidates),
                len(reranked_children),
                len(hydrated),
            )
            return hydrated

        raise ValueError(f"Unsupported strategy: {strategy}")

    def ask(
        self,
        query: str,
        *,
        strategy: RetrievalStrategy = "hybrid_rerank",
        top_k: int | None = None,
        doc_id: str | None = None,
        filename: str | None = None,
        has_table: bool | None = None,
    ) -> AnswerResponse:
        """Run end-to-end synchronous RAG QA."""
        chunks = self.retrieve(
            query,
            strategy=strategy,
            top_k=top_k,
            doc_id=doc_id,
            filename=filename,
            has_table=has_table,
        )
        return self.generator.generate(query, chunks)
