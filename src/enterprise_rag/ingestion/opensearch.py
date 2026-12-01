"""OpenSearch child index for lexical and vector retrieval."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import httpx

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.ingestion.tokenizer import ChineseTokenizer
from enterprise_rag.schemas import ChildChunk, RetrievedChunk


class OpenSearchIndex:
    def __init__(
        self, settings: Settings | None = None, *, client: httpx.Client | None = None
    ) -> None:
        self.settings = settings or get_settings()
        self.name = self.settings.opensearch_index
        username = self.settings.opensearch_username
        self.client = client or httpx.Client(
            base_url=self.settings.opensearch_url,
            auth=(username, self.settings.opensearch_password) if username else None,
            timeout=30.0,
        )
        self.tokenizer = ChineseTokenizer()

    def ensure_index(self) -> None:
        response = self.client.get(f"/{self.name}/_mapping")
        if response.status_code == 404:
            response = self.client.put(f"/{self.name}", json={
                "settings": {"index": {"knn": True, "number_of_replicas": 0}},
                "mappings": {
                    "_meta": {"embedding_model": self.settings.embedding_model},
                    "properties": {
                        **dict.fromkeys(
                            ("chunk_id", "parent_id", "doc_id", "filename", "revision_id"),
                            {"type": "keyword"},
                        ),
                        "lexical_text": {"type": "text", "analyzer": "whitespace"},
                        "content": {"type": "text", "index": False},
                        "heading_path": {"type": "keyword", "index": False},
                        "metadata": {"type": "object", "enabled": False},
                        "has_table": {"type": "boolean"},
                        "embedding": {
                            "type": "knn_vector",
                            "dimension": self.settings.embedding_dim,
                            "method": {"name": "hnsw", "engine": "lucene", "space_type": "cosinesimil"},
                        },
                    },
                },
            })
            if response.is_success:
                return
            if response.status_code == 400 and (
                response.json().get("error", {}).get("type") == "resource_already_exists_exception"
            ):
                response = self.client.get(f"/{self.name}/_mapping")
        response.raise_for_status()
        mapping = response.json()[self.name]["mappings"]
        if (
            mapping["properties"]["embedding"]["dimension"] != self.settings.embedding_dim
            or mapping.get("_meta", {}).get("embedding_model") != self.settings.embedding_model
        ):
            raise ValueError("Embedding model or dimension changed. Use a new OpenSearch index and reingest.")

    def index_chunks(
        self,
        chunks: Sequence[ChildChunk],
        embeddings: Sequence[Sequence[float]],
        revision_id: str,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts must match.")
        if any(len(vector) != self.settings.embedding_dim for vector in embeddings):
            raise ValueError("Embedding dimension does not match the OpenSearch mapping.")
        for offset in range(0, len(chunks), 100):
            lines = []
            for chunk, vector in zip(chunks[offset:offset + 100], embeddings[offset:offset + 100], strict=True):
                lines.append(json.dumps({"index": {"_id": chunk.chunk_id}}))
                lines.append(json.dumps({
                    **chunk.model_dump(mode="json", exclude={"token_count"}),
                    "metadata": {**chunk.metadata, "token_count": chunk.token_count},
                    "lexical_text": " ".join(self.tokenizer.tokenize(chunk.content)),
                    "has_table": bool(chunk.metadata.get("has_table", False)),
                    "embedding": list(vector),
                    "revision_id": revision_id,
                }, ensure_ascii=False, allow_nan=False))
            response = self.client.post(
                f"/{self.name}/_bulk",
                params={"refresh": "wait_for"},
                content=("\n".join(lines) + "\n").encode("utf-8"),
                headers={"Content-Type": "application/x-ndjson"},
            )
            response.raise_for_status()
            result = response.json()
            if result["errors"]:
                statuses = [item["index"]["status"] for item in result["items"] if item["index"]["status"] >= 300]
                raise RuntimeError(f"OpenSearch bulk write failed for {len(statuses)} chunks: {statuses}.")

    def delete_revision(self, revision_id: str) -> None:
        # A failed bulk request may have left successful writes awaiting refresh.
        self.client.post(f"/{self.name}/_refresh").raise_for_status()
        response = self.client.post(
            f"/{self.name}/_delete_by_query",
            params={"refresh": "true"},
            json={"query": {"term": {"revision_id": revision_id}}},
        )
        response.raise_for_status()
        result = response.json()
        if result["failures"] or result.get("timed_out"):
            raise RuntimeError("OpenSearch could not completely delete the inactive revision.")

    def count(self, *, revision_id: str | None = None, excluded: Sequence[str] = ()) -> int:
        query = self._filter(None, None, None, excluded)
        if revision_id:
            query = {"term": {"revision_id": revision_id}}
        response = self.client.post(f"/{self.name}/_count", json={"query": query})
        self._check_search(response)
        return response.json()["count"]

    @staticmethod
    def _filter(
        doc_id: str | None, filename: str | None, has_table: bool | None, excluded: Sequence[str],
    ) -> dict[str, Any]:
        terms = [
            {"term": {field: value}}
            for field, value in (("doc_id", doc_id or None), ("filename", filename or None), ("has_table", has_table))
            if value is not None
        ]
        clauses: dict[str, Any] = {"filter": terms}
        if excluded:
            clauses["must_not"] = [{"terms": {"revision_id": list(excluded)}}]
        return {"bool": clauses}

    @staticmethod
    def _check_search(response: httpx.Response) -> None:
        response.raise_for_status()
        if response.json().get("_shards", {}).get("failed"):
            raise RuntimeError("OpenSearch returned partial results after a shard failure.")

    def search(
        self,
        query: str | Sequence[float],
        *,
        top_k: int,
        doc_id: str | None = None,
        filename: str | None = None,
        has_table: bool | None = None,
        excluded: Sequence[str] = (),
    ) -> list[RetrievedChunk]:
        filters = self._filter(doc_id, filename, has_table, excluded)
        if isinstance(query, str):
            tokens = self.tokenizer.tokenize(query)
            if not tokens:
                return []
            filters["bool"]["must"] = [{"match": {"lexical_text": " ".join(tokens)}}]
            search_query = filters
            source = "bm25"
        else:
            search_query = {"knn": {"embedding": {"vector": list(query), "k": top_k, "filter": filters}}}
            source = "dense"

        response = self.client.post(f"/{self.name}/_search", json={
            "size": top_k,
            "query": search_query,
            "_source": {"excludes": ["embedding", "lexical_text"]},
        })
        self._check_search(response)
        return [
            RetrievedChunk(
                chunk_id=hit["_source"]["chunk_id"],
                parent_id=hit["_source"]["parent_id"],
                doc_id=hit["_source"]["doc_id"],
                filename=hit["_source"]["filename"],
                heading_path=hit["_source"]["heading_path"],
                child_content=hit["_source"]["content"],
                score=hit["_score"],
                source=source,
                metadata=hit["_source"]["metadata"],
            )
            for hit in response.json()["hits"]["hits"]
        ]
