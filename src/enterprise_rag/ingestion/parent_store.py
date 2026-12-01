"""SQLite parent chunks and document revision state."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.schemas import ParentChunk


class ParentStore:
    """SQLite-backed store mapping `parent_id` -> `ParentChunk` for Small-to-Big retrieval."""

    def __init__(self, db_path: Path | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path or (self.settings.storage_dir / f"{self.settings.opensearch_index}-parents.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS parent_chunks (
                    parent_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    heading_path_json TEXT NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL,
                    revision_id TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_parent_doc_id ON parent_chunks (doc_id)"
            )
            if not any(row[1] == "revision_id" for row in conn.execute("PRAGMA table_info(parent_chunks)")):
                conn.execute("ALTER TABLE parent_chunks ADD COLUMN revision_id TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_parent_revision ON parent_chunks (revision_id)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS document_revisions (
                    revision_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 0,
                    fingerprint TEXT NOT NULL,
                    child_count INTEGER NOT NULL
                )
            """)
            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_active_source
                ON document_revisions (source_id) WHERE active = 1
            """)
            conn.execute("CREATE TABLE IF NOT EXISTS revision_epoch (id INTEGER PRIMARY KEY, epoch INTEGER NOT NULL)")
            conn.execute("INSERT OR IGNORE INTO revision_epoch VALUES (1, 0)")

    @contextmanager
    def ingestion_lock(self) -> Iterator[None]:
        """Serialize CLI/API writers sharing the same storage directory."""
        lock_path = self.db_path.with_suffix(".ingestion-lock.db")
        with closing(sqlite3.connect(lock_path, timeout=30)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            yield

    def active_revision(self, source_id: str) -> tuple[str, str, int] | None:
        with closing(self._connect()) as conn:
            return conn.execute(
                "SELECT revision_id, fingerprint, child_count FROM document_revisions WHERE source_id = ? AND active = 1",
                (source_id,),
            ).fetchone()

    def stage(self, source_id: str, revision_id: str, fingerprint: str, child_count: int) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO document_revisions (revision_id, source_id, fingerprint, child_count) VALUES (?, ?, ?, ?)",
                (revision_id, source_id, fingerprint, child_count),
            )
            conn.execute("UPDATE revision_epoch SET epoch = epoch + 1")

    def publish(self, source_id: str, revision_id: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE document_revisions SET active = 0 WHERE source_id = ? AND active = 1", (source_id,))
            conn.execute("UPDATE document_revisions SET active = 1 WHERE revision_id = ?", (revision_id,))
            conn.execute("UPDATE revision_epoch SET epoch = epoch + 1")

    def revision_epoch(self) -> int:
        with closing(self._connect()) as conn:
            return conn.execute("SELECT epoch FROM revision_epoch").fetchone()[0]

    def inactive_revisions(self) -> list[str]:
        with closing(self._connect()) as conn:
            return [row[0] for row in conn.execute("SELECT revision_id FROM document_revisions WHERE active = 0")]

    def forget_revision(self, revision_id: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM parent_chunks WHERE revision_id = ?", (revision_id,))
            conn.execute("DELETE FROM document_revisions WHERE revision_id = ?", (revision_id,))
            conn.execute("UPDATE revision_epoch SET epoch = epoch + 1")

    def upsert_parents(self, parents: Sequence[ParentChunk], *, revision_id: str | None = None) -> int:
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
                revision_id,
            )
            for p in parents
        ]
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO parent_chunks (
                    parent_id, doc_id, filename, heading_path_json, content, token_count, metadata_json, revision_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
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
        with closing(self._connect()) as conn:
            rows = conn.execute(query, unique_ids).fetchall()

        return {row[0]: self._to_parent(row) for row in rows}

    @staticmethod
    def _to_parent(row: tuple) -> ParentChunk:
        return ParentChunk(
            parent_id=row[0],
            doc_id=row[1],
            filename=row[2],
            heading_path=json.loads(row[3]),
            content=row[4],
            token_count=row[5],
            metadata=json.loads(row[6]),
        )

    def all_parents(self) -> list[ParentChunk]:
        with closing(self._connect()) as conn:
            rows = conn.execute("""
                SELECT parent_id, doc_id, filename, heading_path_json, content, token_count, metadata_json
                FROM parent_chunks
                WHERE revision_id IS NULL OR revision_id IN (
                    SELECT revision_id FROM document_revisions WHERE active = 1
                )
                ORDER BY filename, parent_id
            """)
            return [self._to_parent(row) for row in rows]

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all parent chunks belonging to a document."""
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
            return cursor.rowcount

    def count(self) -> int:
        """Return total stored parent chunks."""
        with closing(self._connect()) as conn:
            return conn.execute("""
                SELECT COUNT(*) FROM parent_chunks
                WHERE revision_id IS NULL OR revision_id IN (
                    SELECT revision_id FROM document_revisions WHERE active = 1
                )
            """).fetchone()[0]
