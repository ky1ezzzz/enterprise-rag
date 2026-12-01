"""FastAPI server for Enterprise Knowledge Base RAG."""

import json
from collections.abc import AsyncIterator
from functools import lru_cache

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from enterprise_rag.config import get_settings
from enterprise_rag.generation.generator import RAGService, RetrievalStrategy, build_citations
from enterprise_rag.ingestion.pipeline import IngestionPipeline
from enterprise_rag.schemas import AnswerResponse


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")
    strategy: RetrievalStrategy = Field(default="hybrid_rerank")
    top_k: int = Field(default=5, ge=1, le=20)
    doc_id: str | None = None
    filename: str | None = None
    has_table: bool | None = None


class IngestRequest(BaseModel):
    force_parse: bool = False
    replace_existing: bool = True


class IngestResponse(BaseModel):
    parents_indexed: int
    children_indexed: int
    indexed_children: int


@lru_cache
def get_rag_service() -> RAGService:
    return RAGService(settings=get_settings())


def create_app(rag_service: RAGService | None = None) -> FastAPI:
    app = FastAPI(
        title="Enterprise Knowledge Base RAG API",
        version="0.1.0",
        description="Docling + Parent-Child + OpenSearch (BM25 + Vector) + RRF + Rerank + Citations",
    )

    def _service_dep() -> RAGService:
        return rag_service or get_rag_service()

    @app.get("/health")
    def health(service: RAGService = Depends(_service_dep)) -> dict[str, object]:
        retriever = service.retriever
        index = retriever.index
        try:
            children = index.count(excluded=retriever.parent_store.inactive_revisions())
        except (httpx.HTTPError, RuntimeError):
            return {"status": "degraded", "opensearch_ok": False, "index": index.name}

        return {
            "status": "ok",
            "opensearch_ok": True,
            "index": index.name,
            "indexed_children": children,
            "parent_chunks": retriever.parent_store.count(),
        }

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(req: IngestRequest, service: RAGService = Depends(_service_dep)) -> IngestResponse:
        retriever = service.retriever
        pipeline = IngestionPipeline(
            settings=service.settings,
            parent_store=retriever.parent_store,
            index=retriever.index,
        )
        parents, children = pipeline.ingest_directory(
            force_parse=req.force_parse,
            replace_existing=req.replace_existing,
        )
        return IngestResponse(
            parents_indexed=len(parents),
            children_indexed=len(children),
            indexed_children=pipeline.index.count(excluded=pipeline.parent_store.inactive_revisions()),
        )

    @app.post("/query", response_model=AnswerResponse)
    def query(
        req: QueryRequest,
        service: RAGService = Depends(_service_dep),
    ) -> AnswerResponse:
        try:
            return service.ask(
                req.query,
                strategy=req.strategy,
                top_k=req.top_k,
                doc_id=req.doc_id,
                filename=req.filename,
                has_table=req.has_table,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/query/stream")
    async def query_stream(
        req: QueryRequest,
        service: RAGService = Depends(_service_dep),
    ) -> StreamingResponse:
        chunks = service.retrieve(
            req.query,
            strategy=req.strategy,
            top_k=req.top_k,
            doc_id=req.doc_id,
            filename=req.filename,
            has_table=req.has_table,
        )
        citations = [c.model_dump() for c in build_citations(chunks)]

        async def event_stream() -> AsyncIterator[str]:
            yield f"event: citations\ndata: {json.dumps(citations, ensure_ascii=False)}\n\n"
            async for token in service.generator.astream(req.query, chunks):
                yield f"event: token\ndata: {json.dumps({'delta': token}, ensure_ascii=False)}\n\n"
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


app = create_app()
