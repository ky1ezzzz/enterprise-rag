"""Vector storage (Qdrant) and ParentChunk relational lookup store (SQLite)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Sequence

from loguru import logger
from qdrant_client import QdrantClient, models

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.schemas import ChildChunk, ParentChunk, RetrievedChunk


def chunk_id_to_uuid(chunk_id: str) -> str:
    """Convert a deterministic string chunk_id into a deterministic UUIDv5 for Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"enterprise-rag:{chunk_id}"))


class ParentStore:
    """SQLite-backed store mapping `parent_id` -> `ParentChunk` for Small-to-Big retrieval."""

    def __init__(self, db_path: Path | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path or (self.settings.storage_dir / "parent_store.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS parent_chunks (
                    parent_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    heading_path_json TEXT NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_parent_doc_id ON parent_chunks (doc_id)"
            )

    def upsert_parents(self, parents: Sequence[ParentChunk]) -> int:
        """Insert or replace parent chunks in SQLite."""
        if not parents:
            return 0
        rows = [
            (
                p.parent_id,
                p.doc_id,
                p.filename,
                json.dumps(p.heading_path, ensure_ascii=False),
                p.content,
                p.token_count,
                json.dumps(p.metadata, ensure_ascii=False),
            )
            for p in parents
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO parent_chunks (
                    parent_id, doc_id, filename, heading_path_json, content, token_count, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def get_parents(self, parent_ids: Sequence[str]) -> dict[str, ParentChunk]:
        """Fetch multiple ParentChunks by ID in one query."""
        unique_ids = list(dict.fromkeys(pid for pid in parent_ids if pid))
        if not unique_ids:
            return {}
        placeholders = ",".join("?" for _ in unique_ids)
        query = (
            "SELECT parent_id, doc_id, filename, heading_path_json, content, token_count, metadata_json "
            f"FROM parent_chunks WHERE parent_id IN ({placeholders})"
        )
        with self._connect() as conn:
            rows = conn.execute(query, unique_ids).fetchall()

        result: dict[str, ParentChunk] = {}
        for row in rows:
            result[row[0]] = ParentChunk(
                parent_id=row[0],
                doc_id=row[1],
                filename=row[2],
                heading_path=json.loads(row[3]),
                content=row[4],
                token_count=row[5],
                metadata=json.loads(row[6]),
            )
        return result

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all parent chunks belonging to a document."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
            return cursor.rowcount

    def count(self) -> int:
        """Return total stored parent chunks."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM parent_chunks").fetchone()
            return int(row[0]) if row else 0


class QdrantVectorStore:
    """Qdrant vector store with HNSW config, payload indexes, and idempotent upserts."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        collection_name: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = collection_name or self.settings.qdrant_collection
        self.client = client or QdrantClient(
            host=self.settings.qdrant_host,
            port=self.settings.qdrant_port,
            grpc_port=self.settings.qdrant_grpc_port,
            prefer_grpc=self.settings.qdrant_prefer_grpc,
            timeout=30.0,
        )

    def ensure_collection(self) -> None:
        """Create the Qdrant collection with HNSW and payload indexes if it does not exist."""
        if self.client.collection_exists(self.collection_name):
            info = self.client.get_collection(self.collection_name)
            vectors_cfg = info.config.params.vectors
            existing_size = getattr(vectors_cfg, "size", None)
            if existing_size is not None and existing_size != self.settings.embedding_dim:
                raise ValueError(
                    f"Collection '{self.collection_name}' has dim={existing_size}, "
                    f"but EMBEDDING_DIM={self.settings.embedding_dim}."
                )
            return

        logger.info(
            "Creating Qdrant collection '{}' (dim={}, distance=COSINE, HNSW m=16, ef_construct=100)",
            self.collection_name,
            self.settings.embedding_dim,
        )
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.settings.embedding_dim,
                distance=models.Distance.COSINE,
            ),
            hnsw_config=models.HnswConfigDiff(
                m=16,
                ef_construct=100,
            ),
        )

        # Create payload indexes for fast metadata-filtered retrieval.
        for field_name, field_type in (
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("filename", models.PayloadSchemaType.KEYWORD),
            ("parent_id", models.PayloadSchemaType.KEYWORD),
            ("has_table", models.PayloadSchemaType.BOOL),
        ):
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_type,
            )

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Remove all child points belonging to `doc_id` before re-indexing."""
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def upsert_chunks(
        self,
        chunks: Sequence[ChildChunk],
        embeddings: Sequence[Sequence[float]],
        *,
        batch_size: int = 100,
    ) -> int:
        """Idempotently upsert ChildChunks and their dense embeddings into Qdrant."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        self.ensure_collection()
        points = [
            models.PointStruct(
                id=chunk_id_to_uuid(chunk.chunk_id),
                vector=list(vec),
                payload={
                    "chunk_id": chunk.chunk_id,
                    "parent_id": chunk.parent_id,
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "heading_path": chunk.heading_path,
                    "content": chunk.content,
                    "token_count": chunk.token_count,
                    "page_numbers": chunk.metadata.get("page_numbers", []),
                    "has_table": bool(chunk.metadata.get("has_table", False)),
                },
            )
            for chunk, vec in zip(chunks, embeddings, strict=True)
        ]

        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )
        logger.info("Upserted {} vectors into Qdrant collection '{}'", len(points), self.collection_name)
        return len(points)

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int | None = None,
        doc_id: str | None = None,
        filename: str | None = None,
        has_table: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense ANN search with optional metadata filters via `query_points`."""
        limit = top_k or self.settings.dense_top_k
        conditions: list[models.Condition] = []
        if doc_id:
            conditions.append(
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
            )
        if filename:
            conditions.append(
                models.FieldCondition(key="filename", match=models.MatchValue(value=filename))
            )
        if has_table is not None:
            conditions.append(
                models.FieldCondition(key="has_table", match=models.MatchValue(value=has_table))
            )

        query_filter = models.Filter(must=conditions) if conditions else None
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload: dict[str, Any] = point.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    parent_id=str(payload.get("parent_id", "")),
                    doc_id=str(payload.get("doc_id", "")),
                    filename=str(payload.get("filename", "")),
                    heading_path=list(payload.get("heading_path", [])),
                    child_content=str(payload.get("content", "")),
                    score=float(point.score),
                    source="dense",
                    metadata={
                        "page_numbers": payload.get("page_numbers", []),
                        "has_table": payload.get("has_table", False),
                        "token_count": payload.get("token_count", 0),
                    },
                )
            )
        return results

    def count(self) -> int:
        """Return total vectors currently indexed in the collection."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        result = self.client.count(collection_name=self.collection_name, exact=True)
        return int(result.count)
