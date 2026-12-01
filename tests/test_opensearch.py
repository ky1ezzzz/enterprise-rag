import json
import os
from uuid import uuid4

import httpx
import pytest

from enterprise_rag.config import Settings
from enterprise_rag.ingestion.opensearch import OpenSearchIndex
from enterprise_rag.ingestion.pipeline import IngestionPipeline
from enterprise_rag.retrieval.hybrid import HybridRetriever
from enterprise_rag.schemas import ChildChunk


def test_bulk_reports_item_failure_even_with_successful_http_status():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/enterprise-kb/_bulk"
        assert request.url.params["refresh"] == "wait_for"
        assert request.content.endswith(b"\n")
        action, record = map(json.loads, request.content.splitlines())
        assert action == {"index": {"_id": "child-1"}}
        assert "xgboost" in record["lexical_text"]
        assert record["embedding"] == [1.0, 0.0]
        return httpx.Response(200, json={"errors": True, "items": [{"index": {"status": 400}}]})

    settings = Settings(_env_file=None, embedding_dim=2)
    chunk = ChildChunk(
        chunk_id="child-1", parent_id="p1", doc_id="d1", filename="demo.txt",
        content="XGBoost 二阶展开", metadata={"has_table": False},
    )
    with httpx.Client(base_url=settings.opensearch_url, transport=httpx.MockTransport(handler)) as client:
        index = OpenSearchIndex(settings, client=client)
        with pytest.raises(RuntimeError, match="bulk write failed"):
            index.index_chunks([chunk], [[1.0, 0.0]], "revision-1")


def _test_transport() -> httpx.MockTransport:
    mapping = {}
    records = {}

    def matches(query, record):
        if "term" in query:
            field, value = next(iter(query["term"].items()))
            return record[field] == value
        if "terms" in query:
            field, values = next(iter(query["terms"].items()))
            return record[field] in values
        if "match" in query:
            return bool(set(query["match"]["lexical_text"].split()) & set(record["lexical_text"].split()))
        clauses = query["bool"]
        return (
            all(matches(clause, record) for clause in clauses.get("filter", []) + clauses.get("must", []))
            and not any(matches(clause, record) for clause in clauses.get("must_not", []))
        )

    def handler(request: httpx.Request) -> httpx.Response:
        _, name, *parts = request.url.path.split("/")
        route = parts[0] if parts else ""
        if request.method == "PUT":
            mapping.update(json.loads(request.content)["mappings"])
            return httpx.Response(200, json={"acknowledged": True})
        if request.method == "DELETE":
            records.clear()
            return httpx.Response(200, json={"acknowledged": True})
        if route == "_mapping":
            if not mapping:
                return httpx.Response(404, json={"error": "Index not found"})
            return httpx.Response(200, json={name: {"mappings": mapping}})
        if route == "_refresh":
            return httpx.Response(200, json={})
        if route == "_bulk":
            lines = list(map(json.loads, request.content.splitlines()))
            for action, record in zip(lines[::2], lines[1::2], strict=True):
                records[action["index"]["_id"]] = record
            return httpx.Response(200, json={"errors": False})

        body = json.loads(request.content)
        query = body["query"]
        if route == "_delete_by_query":
            for key, record in list(records.items()):
                if matches(query, record):
                    del records[key]
            return httpx.Response(200, json={"failures": []})
        if route == "_count":
            return httpx.Response(200, json={"count": sum(matches(query, record) for record in records.values())})
        assert route == "_search"
        knn = query.get("knn", {}).get("embedding")
        if knn:
            query = knn["filter"]
        hits = [
            {
                "_source": record,
                "_score": sum(a * b for a, b in zip(knn["vector"], record["embedding"], strict=True)) if knn else 1.0,
            }
            for record in records.values()
            if matches(query, record)
        ]
        hits.sort(key=lambda hit: hit["_score"], reverse=True)
        return httpx.Response(200, json={"hits": {"hits": hits[:body["size"]]}})

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("live", [False, True], ids=["http-contract", "live"])
def test_incremental_ingestion_and_retrieval(tmp_path, monkeypatch, live):
    url = os.getenv("OPENSEARCH_TEST_URL") if live else "http://opensearch.test"
    if not url:
        pytest.skip("Set OPENSEARCH_TEST_URL to run against a local OpenSearch instance.")

    class TestEmbedder:
        def embed_texts(self, texts):
            return [self.embed_query(text) for text in texts]

        def embed_query(self, text):
            return [0.0, 1.0] if "Bagging" in text else [1.0, 0.0]

    settings = Settings(
        _env_file=None,
        raw_dir=tmp_path / "raw",
        storage_dir=tmp_path / "storage",
        parsed_dir=tmp_path / "parsed",
        eval_dir=tmp_path / "eval",
        opensearch_url=url,
        opensearch_index=f"rag-test-{uuid4().hex}",
        embedding_dim=2,
    )
    settings.ensure_directories()
    embedder = TestEmbedder()
    transport = None if live else _test_transport()
    with httpx.Client(base_url=url, timeout=30, transport=transport) as client:
        index = OpenSearchIndex(settings, client=client)
        pipeline = IngestionPipeline(settings, index=index, embedder=embedder)
        retriever = HybridRetriever(settings, index=index, parent_store=pipeline.parent_store, embedder=embedder)
        policy = settings.raw_dir / "policy.txt"
        policy.write_text("XGBoost 使用二阶展开。旧标准为 500 元。", encoding="utf-8")
        try:
            old_parents, old_children = pipeline.ingest_directory()
            assert old_parents and old_children
            old_doc = old_children[0].doc_id
            assert pipeline.ingest_directory() == ([], [])

            (settings.raw_dir / "other.txt").write_text("Bagging 使用有放回抽样。", encoding="utf-8")
            assert pipeline.ingest_directory()[1]
            dense = retriever.retrieve("Bagging", mode="dense")
            assert dense[0].filename == "other.txt"
            lexical = retriever.retrieve("XGBoost", mode="bm25", filename="policy.txt", has_table=False)
            assert lexical[0].parent_id == old_parents[0].parent_id
            assert lexical[0].parent_content

            policy.write_text("HNSW 构建近邻图。新标准为 600 元。", encoding="utf-8")
            assert pipeline.ingest_directory(replace_existing=False) == ([], [])
            original_write = index.index_chunks

            def fail_after_write(chunks, embeddings, revision):
                original_write(chunks[:1], embeddings[:1], revision)
                raise RuntimeError("simulated partial bulk write")

            with monkeypatch.context() as patch:
                patch.setattr(index, "index_chunks", fail_after_write)
                with pytest.raises(RuntimeError, match="simulated partial"):
                    pipeline.ingest_directory()
            assert retriever.retrieve("XGBoost", mode="bm25", doc_id=old_doc)
            assert not retriever.retrieve("HNSW", mode="bm25")

            assert pipeline.ingest_directory()[1]
            assert not retriever.retrieve("XGBoost", mode="bm25", doc_id=old_doc)
            hybrid = retriever.retrieve("HNSW", mode="hybrid", filename="policy.txt")
            assert hybrid[0].source == "rrf"
            assert set(hybrid[0].metadata["fusion_details"]) == {"dense", "bm25"}
            assert "600" in hybrid[0].parent_content
            assert index.count() == pipeline.parent_store.count() == 2
        finally:
            response = client.delete(f"/{index.name}")
            if response.status_code != 404:
                response.raise_for_status()
