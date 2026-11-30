import json
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from enterprise_rag.api.app import create_app
from enterprise_rag.config import Settings
from enterprise_rag.generation.generator import (
    RAGGenerator,
    RAGService,
    build_citations,
    format_context_blocks,
)
from enterprise_rag.ingestion.vector_store import ParentStore
from enterprise_rag.retrieval.bm25 import ChineseBM25Index
from enterprise_rag.retrieval.hybrid import HybridRetriever
from enterprise_rag.retrieval.reranker import CrossEncoderReranker
from enterprise_rag.schemas import ChildChunk, ParentChunk, RetrievedChunk


def _test_settings(tmp_path) -> Settings:
    settings = Settings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        parsed_dir=tmp_path / "data" / "parsed",
        storage_dir=tmp_path / "data" / "storage",
        eval_dir=tmp_path / "data" / "eval",
        llm_api_key="dummy-llm",
        rerank_api_key="dummy-rerank",
        rerank_top_n=2,
        rrf_top_n=5,
    )
    settings.ensure_directories()
    return settings


def test_reranker_reorders_candidates_and_handles_fallback(tmp_path):
    settings = _test_settings(tmp_path)
    candidates = [
        RetrievedChunk(
            chunk_id="c1", parent_id="p1", doc_id="d1", filename="a.pdf",
            child_content="普通文本", score=0.032, source="rrf",
        ),
        RetrievedChunk(
            chunk_id="c2", parent_id="p2", doc_id="d1", filename="a.pdf",
            child_content="XGBoost 使用二阶泰勒展开", score=0.016, source="rrf",
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == settings.rerank_model
        assert len(body["documents"]) == 2
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.96},
                    {"index": 0, "relevance_score": 0.12},
                ]
            },
        )

    reranker = CrossEncoderReranker(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )
    reranked = reranker.rerank("XGBoost 原理", candidates, top_n=2)
    assert [c.chunk_id for c in reranked] == ["c2", "c1"]
    assert reranked[0].source == "rerank"
    assert reranked[0].score == 0.96
    assert reranked[0].metadata["pre_rerank_source"] == "rrf"

    # Error fallback returns original order gracefully
    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad request"})

    fallback_reranker = CrossEncoderReranker(
        settings=settings,
        transport=httpx.MockTransport(error_handler),
        fallback_on_error=True,
    )
    fallback_res = fallback_reranker.rerank("XGBoost 原理", candidates, top_n=1)
    assert [c.chunk_id for c in fallback_res] == ["c1"]


def test_rag_service_hybrid_rerank_and_fastapi_endpoints(tmp_path):
    settings = _test_settings(tmp_path)

    parent_store = ParentStore(db_path=tmp_path / "parents.db", settings=settings)
    parent_store.upsert_parents(
        [
            ParentChunk(
                parent_id="p1", doc_id="d1", filename="ml.pdf",
                heading_path=["第三章", "XGBoost"],
                content="XGBoost 对目标函数进行二阶泰勒展开，并显式加入正则项防止过拟合。",
                token_count=30,
            ),
            ParentChunk(
                parent_id="p2", doc_id="d1", filename="ml.pdf",
                heading_path=["第二章", "随机森林"],
                content="随机森林基于 Bagging 思想对样本和特征做随机采样。",
                token_count=25,
            ),
        ]
    )

    bm25 = ChineseBM25Index(settings=settings)
    bm25.build(
        [
            ChildChunk(
                chunk_id="c1", parent_id="p1", doc_id="d1", filename="ml.pdf",
                heading_path=["第三章", "XGBoost"],
                content="XGBoost 二阶泰勒展开", token_count=12,
            ),
            ChildChunk(
                chunk_id="c2", parent_id="p2", doc_id="d1", filename="ml.pdf",
                heading_path=["第二章", "随机森林"],
                content="随机森林 Bagging", token_count=10,
            ),
        ],
        persist=False,
    )

    class _FakeEmbedder:
        def embed_query(self, q: str) -> list[float]:
            return [1.0, 0.0]

    class _FakeVectorStore:
        def search(self, vec, **kwargs):
            return [
                RetrievedChunk(
                    chunk_id="c3", parent_id="p1", doc_id="d1", filename="ml.pdf",
                    child_content="XGBoost 正则项", score=0.8, source="dense",
                ),
                RetrievedChunk(
                    chunk_id="c2", parent_id="p2", doc_id="d1", filename="ml.pdf",
                    heading_path=["第二章", "随机森林"],
                    child_content="随机森林 Bagging", score=0.7, source="dense",
                ),
                RetrievedChunk(
                    chunk_id="c1", parent_id="p1", doc_id="d1", filename="ml.pdf",
                    heading_path=["第三章", "XGBoost"],
                    child_content="XGBoost 二阶泰勒展开", score=0.65, source="dense",
                ),
            ][:kwargs["top_k"]]

        def count(self) -> int:
            return 2

    retriever = HybridRetriever(
        settings=settings,
        embedder=_FakeEmbedder(),
        vector_store=_FakeVectorStore(),
        bm25_index=bm25,
        parent_store=parent_store,
    )

    def rerank_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        # Rank whichever doc contains XGBoost first
        scores = [
            {"index": i, "relevance_score": 0.99 if "XGBoost" in doc else 0.15}
            for i, doc in enumerate(body["documents"])
        ]
        scores.sort(key=lambda x: x["relevance_score"], reverse=True)
        return httpx.Response(200, json={"results": scores[:body["top_n"]]})

    reranker = CrossEncoderReranker(settings=settings, transport=httpx.MockTransport(rerank_handler))

    class _FakeChatCompletions:
        def create(self, model, temperature, messages):
            assert "XGBoost 对目标函数进行二阶泰勒展开" in messages[1]["content"]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="XGBoost 使用二阶泰勒展开并引入正则项控制复杂度 [1]。"
                        )
                    )
                ]
            )

    generator = RAGGenerator(
        settings=settings,
        sync_client=SimpleNamespace(chat=SimpleNamespace(completions=_FakeChatCompletions())),
    )

    service = RAGService(
        settings=settings,
        retriever=retriever,
        reranker=reranker,
        generator=generator,
    )

    resp = service.ask("XGBoost 的核心原理是什么？", strategy="hybrid_rerank", top_k=2)
    assert "[1]" in resp.answer
    assert len(resp.citations) == 2
    assert resp.citations[0].parent_id == "p1"
    assert len(resp.retrieved_contexts) == 2
    hybrid = service.retrieve("XGBoost", strategy="hybrid", top_k=2)
    assert [chunk.parent_id for chunk in hybrid] == ["p1", "p2"]

    context_str, raw_list = format_context_blocks(service.retrieve("XGBoost", strategy="hybrid_rerank"))
    assert "[来源 1]" in context_str
    assert len(build_citations(service.retrieve("XGBoost", strategy="hybrid_rerank"))) == 2

    app = create_app(rag_service=service)
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"
    assert health_resp.json()["qdrant_vectors"] == 2

    query_resp = client.post("/query", json={"query": "XGBoost 原理", "strategy": "hybrid_rerank", "top_k": 2})
    assert query_resp.status_code == 200
    assert query_resp.json()["citations"][0]["filename"] == "ml.pdf"
