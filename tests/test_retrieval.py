import pytest

from enterprise_rag.config import Settings
from enterprise_rag.ingestion.vector_store import ParentStore
from enterprise_rag.retrieval.bm25 import ChineseBM25Index, ChineseTokenizer
from enterprise_rag.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from enterprise_rag.schemas import ChildChunk, ParentChunk, RetrievedChunk


def _test_settings(tmp_path) -> Settings:
    settings = Settings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        parsed_dir=tmp_path / "data" / "parsed",
        storage_dir=tmp_path / "data" / "storage",
        eval_dir=tmp_path / "data" / "eval",
        rrf_k=60,
        rrf_top_n=10,
    )
    settings.ensure_directories()
    return settings


def _make_chunk(cid: str, pid: str, doc_id: str, text: str, *, has_table: bool = False) -> ChildChunk:
    return ChildChunk(
        chunk_id=cid,
        parent_id=pid,
        doc_id=doc_id,
        filename=f"{doc_id}.pdf",
        heading_path=["测试章节"],
        content=text,
        token_count=20,
        metadata={"has_table": has_table},
    )


def test_chinese_tokenizer_preserves_technical_terms_and_filters_stopwords():
    tokenizer = ChineseTokenizer()
    tokens = tokenizer.tokenize("XGBoost和GBDT的区别是什么？k-means聚类如何工作。")
    assert "xgboost" in tokens
    assert "gbdt" in tokens
    assert "k-means" in tokens
    assert "的" not in tokens
    assert "什么" not in tokens


def test_bm25_index_build_save_load_and_filter(tmp_path):
    settings = _test_settings(tmp_path)
    chunks = [
        _make_chunk("c1", "p1", "d1", "XGBoost 对代价函数进行二阶泰勒展开并加入正则项。"),
        _make_chunk("c2", "p2", "d1", "随机森林采用 Bagging 思想对样本进行有放回抽样。"),
        _make_chunk("c3", "p3", "d2", "| 模型 | XGBoost |\n| --- | --- |", has_table=True),
    ]

    index = ChineseBM25Index(settings=settings)
    assert index.build(chunks, persist=True) == 3

    reloaded = ChineseBM25Index(settings=settings)
    assert reloaded.load() is True
    assert reloaded.size == 3

    hits = reloaded.search("XGBoost 二阶泰勒", top_k=3)
    assert len(hits) >= 1
    assert hits[0].chunk_id == "c1"
    assert hits[0].source == "bm25"

    table_only = reloaded.search("XGBoost", top_k=3, has_table=True)
    assert [h.chunk_id for h in table_only] == ["c3"]


def test_reciprocal_rank_fusion_computes_exact_scores():
    c1_dense = RetrievedChunk(
        chunk_id="c1", parent_id="p1", doc_id="d1", filename="a.pdf",
        child_content="doc1", score=0.9, source="dense",
    )
    c2_dense = RetrievedChunk(
        chunk_id="c2", parent_id="p2", doc_id="d1", filename="a.pdf",
        child_content="doc2", score=0.8, source="dense",
    )
    c2_bm25 = c2_dense.model_copy(update={"score": 5.2, "source": "bm25"})
    c3_bm25 = RetrievedChunk(
        chunk_id="c3", parent_id="p3", doc_id="d1", filename="a.pdf",
        child_content="doc3", score=3.1, source="bm25",
    )

    fused = reciprocal_rank_fusion([ [c1_dense, c2_dense], [c2_bm25, c3_bm25] ], k=60, top_n=5)
    assert [item.chunk_id for item in fused] == ["c2", "c1", "c3"]
    assert fused[0].score == pytest.approx((1.0 / 62) + (1.0 / 61))
    assert fused[0].source == "rrf"
    assert set(fused[0].metadata["fusion_details"].keys()) == {"dense", "bm25"}


def test_hybrid_retriever_hydrates_and_deduplicates_parents(tmp_path):
    settings = _test_settings(tmp_path)
    parent_store = ParentStore(db_path=tmp_path / "parents.db", settings=settings)
    parent_store.upsert_parents(
        [
            ParentChunk(
                parent_id="p1",
                doc_id="d1",
                filename="a.pdf",
                heading_path=["第一章"],
                content="完整父块内容P1",
                token_count=50,
            ),
            ParentChunk(
                parent_id="p2",
                doc_id="d1",
                filename="a.pdf",
                heading_path=["第二章"],
                content="完整父块内容P2",
                token_count=40,
            ),
        ]
    )

    bm25 = ChineseBM25Index(settings=settings)
    bm25.build(
        [
            _make_chunk("c1", "p1", "d1", "XGBoost 泰勒展开"),
            _make_chunk("c2", "p1", "d1", "XGBoost 正则项"),
            _make_chunk("c3", "p2", "d1", "RandomForest Bagging"),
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
                    chunk_id="c2", parent_id="p1", doc_id="d1", filename="a.pdf",
                    child_content="XGBoost 正则项", score=0.95, source="dense",
                ),
                RetrievedChunk(
                    chunk_id="c3", parent_id="p2", doc_id="d1", filename="a.pdf",
                    child_content="RandomForest Bagging", score=0.70, source="dense",
                ),
            ]

    retriever = HybridRetriever(
        settings=settings,
        embedder=_FakeEmbedder(),
        vector_store=_FakeVectorStore(),
        bm25_index=bm25,
        parent_store=parent_store,
    )

    results = retriever.retrieve("XGBoost", mode="hybrid", top_k=5, deduplicate_parents=True)
    # c1 and c2 both belong to p1 -> deduplicated into a single parent p1, plus p2
    assert [r.parent_id for r in results] == ["p1", "p2"]
    assert results[0].parent_content == "完整父块内容P1"
    assert set(results[0].metadata["matched_child_ids"]) == {"c1", "c2"}
