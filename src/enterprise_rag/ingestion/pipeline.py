"""End-to-end document ingestion pipeline: Parse -> Chunk -> Embed -> ParentStore & Qdrant."""

from __future__ import annotations

from pathlib import Path

from loguru import logger

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.ingestion.chunker import ParentChildChunker
from enterprise_rag.ingestion.embedder import EmbeddingClient
from enterprise_rag.ingestion.parser import EnterpriseDocumentParser
from enterprise_rag.ingestion.vector_store import ParentStore, QdrantVectorStore
from enterprise_rag.retrieval.bm25 import ChineseBM25Index
from enterprise_rag.schemas import ChildChunk, ParentChunk


class IngestionPipeline:
    """Coordinates parsing, Parent-Child chunking, embedding, and dual storage."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        parser: EnterpriseDocumentParser | None = None,
        chunker: ParentChildChunker | None = None,
        embedder: EmbeddingClient | None = None,
        parent_store: ParentStore | None = None,
        vector_store: QdrantVectorStore | None = None,
        bm25_index: ChineseBM25Index | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.parser = parser or EnterpriseDocumentParser(settings=self.settings)
        self.chunker = chunker or ParentChildChunker(settings=self.settings)
        self.embedder = embedder or EmbeddingClient(settings=self.settings)
        self.parent_store = parent_store or ParentStore(settings=self.settings)
        self.vector_store = vector_store or QdrantVectorStore(settings=self.settings)
        self.bm25_index = bm25_index or ChineseBM25Index(settings=self.settings)

    def ingest_directory(
        self,
        input_dir: Path | None = None,
        *,
        force_parse: bool = False,
        replace_existing: bool = True,
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """Parse, chunk, embed, and index all supported documents in `input_dir`."""
        docs = self.parser.parse_directory(input_dir=input_dir, force=force_parse)
        if not docs:
            return [], []

        all_parents, all_children = self.chunker.chunk_documents(docs, persist=True)
        if not all_children:
            return all_parents, all_children

        if replace_existing:
            self.vector_store.ensure_collection()
            for doc in docs:
                self.vector_store.delete_by_doc_id(doc.doc_id)
                self.parent_store.delete_by_doc_id(doc.doc_id)

        logger.info("Generating dense embeddings for {} child chunks...", len(all_children))
        embeddings = self.embedder.embed_texts([c.content for c in all_children])

        self.parent_store.upsert_parents(all_parents)
        self.vector_store.upsert_chunks(all_children, embeddings)
        self.bm25_index.build(all_children, persist=True)

        logger.info(
            "Ingestion complete: docs={}, parents_in_db={}, vectors_in_qdrant={}, bm25_chunks={}",
            len(docs),
            self.parent_store.count(),
            self.vector_store.count(),
            self.bm25_index.size,
        )
        return all_parents, all_children


if __name__ == "__main__":
    pipeline = IngestionPipeline()
    parents, children = pipeline.ingest_directory()
    print(
        f"[OK] Indexed {len(parents)} parents & {len(children)} children | "
        f"ParentStore={pipeline.parent_store.count()} | "
        f"Qdrant={pipeline.vector_store.count()}"
    )
