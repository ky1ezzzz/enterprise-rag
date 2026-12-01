"""Incrementally publish parsed document revisions to OpenSearch."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import httpx
from loguru import logger

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.ingestion.chunker import ParentChildChunker
from enterprise_rag.ingestion.embedder import EmbeddingClient
from enterprise_rag.ingestion.opensearch import OpenSearchIndex
from enterprise_rag.ingestion.parent_store import ParentStore
from enterprise_rag.ingestion.parser import EnterpriseDocumentParser
from enterprise_rag.schemas import ChildChunk, ParentChunk


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        parser: EnterpriseDocumentParser | None = None,
        chunker: ParentChildChunker | None = None,
        embedder: EmbeddingClient | None = None,
        parent_store: ParentStore | None = None,
        index: OpenSearchIndex | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.parser = parser or EnterpriseDocumentParser(settings=self.settings)
        self.chunker = chunker or ParentChildChunker(settings=self.settings)
        self._embedder = embedder
        self.parent_store = parent_store or ParentStore(settings=self.settings)
        self.index = index or OpenSearchIndex(settings=self.settings)

    def ingest_directory(
        self,
        input_dir: Path | None = None,
        *,
        force_parse: bool = False,
        replace_existing: bool = True,
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """Index new or changed files. Keep prior revisions when replacement is disabled."""
        all_parents: list[ParentChunk] = []
        all_children: list[ChildChunk] = []
        with self.parent_store.ingestion_lock():
            self.index.ensure_index()
            self._cleanup_inactive()
            for doc in self.parser.parse_directory(input_dir=input_dir, force=force_parse):
                source_id = os.path.normcase(str(Path(doc.source_path).resolve()))
                fingerprint = (
                    f"{doc.doc_id}:{self.settings.parent_chunk_size}:"
                    f"{self.settings.child_chunk_size}:{self.settings.child_chunk_overlap}"
                )
                previous = self.parent_store.active_revision(source_id)
                if previous is not None:
                    revision_id, previous_fingerprint, child_count = previous
                    unchanged = previous_fingerprint == fingerprint and not force_parse
                    if (unchanged or not replace_existing) and (
                        self.index.count(revision_id=revision_id) == child_count
                    ):
                        continue
                    if not replace_existing and previous_fingerprint != fingerprint:
                        raise ValueError("Stored revision is incomplete. Reingest with replace_existing enabled.")

                parents, children = self.chunker.chunk_document(doc)
                if children and self._embedder is None:
                    self._embedder = EmbeddingClient(settings=self.settings)
                embeddings = self._embedder.embed_texts([c.content for c in children]) if children else []
                revision_id = uuid4().hex
                parents = [
                    parent.model_copy(update={"parent_id": f"{revision_id}-{parent.parent_id}"})
                    for parent in parents
                ]
                children = [
                    child.model_copy(update={
                        "chunk_id": f"{revision_id}-{child.chunk_id}",
                        "parent_id": f"{revision_id}-{child.parent_id}",
                    })
                    for child in children
                ]

                # The retriever excludes staged revisions until all child writes succeed.
                self.parent_store.stage(source_id, revision_id, fingerprint, len(children))
                self.parent_store.upsert_parents(parents, revision_id=revision_id)
                self.index.index_chunks(children, embeddings, revision_id)
                self.parent_store.publish(source_id, revision_id)
                all_parents.extend(parents)
                all_children.extend(children)
            self._cleanup_inactive()
        return all_parents, all_children

    def _cleanup_inactive(self) -> None:
        for revision in self.parent_store.inactive_revisions():
            try:
                self.index.delete_revision(revision)
            except (httpx.HTTPError, RuntimeError) as exc:
                logger.warning("Inactive revision {} still awaits cleanup: {}", revision, exc)
            else:
                self.parent_store.forget_revision(revision)


if __name__ == "__main__":
    pipeline = IngestionPipeline()
    parents, children = pipeline.ingest_directory()
    print(f"[OK] Published {len(parents)} parent and {len(children)} child chunks")
