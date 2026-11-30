import json
from types import SimpleNamespace

from enterprise_rag.config import Settings
from enterprise_rag.evaluation.dataset_builder import EvalDatasetBuilder, EvalSample
from enterprise_rag.evaluation.evaluator import AblationRunner, RagasEvaluator
from enterprise_rag.schemas import AnswerResponse, ParentChunk


def _test_settings(tmp_path) -> Settings:
    settings = Settings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        parsed_dir=tmp_path / "data" / "parsed",
        storage_dir=tmp_path / "data" / "storage",
        eval_dir=tmp_path / "data" / "eval",
        llm_api_key="dummy-llm",
        embedding_api_key="dummy-emb",
        rerank_top_n=2,
    )
    settings.ensure_directories()
    return settings


def test_eval_dataset_builder_synthesizes_and_caches(tmp_path):
    settings = _test_settings(tmp_path)
    parents = [
        ParentChunk(
            parent_id=f"p{i}",
            doc_id="d1",
            filename="ml.pdf",
            heading_path=[f"章节{i}"],
            content=f"测试知识点内容 {i}",
            token_count=20,
        )
        for i in range(1, 5)
    ]
    (settings.storage_dir / "parents.json").write_text(
        json.dumps([p.model_dump() for p in parents], ensure_ascii=False),
        encoding="utf-8",
    )

    class _FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "question": "测试问题是什么？",
                                    "ground_truth": "测试标准答案。",
                                    "category": "concept_comparison",
                                },
                                ensure_ascii=False,
                            )
                        )
                    )
                ]
            )

    builder = EvalDatasetBuilder(
        settings=settings,
        sync_client=SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
    )
    samples = builder.build_or_load(num_samples=2)
    assert len(samples) == 2
    assert samples[0].category == "concept_comparison"
    assert (settings.eval_dir / "eval_dataset.json").exists()

    # Cached load works without calling client again
    cached = builder.build_or_load(num_samples=2, force=False)
    assert len(cached) == 2


def test_ablation_runner_computes_metrics_and_saves_markdown_report(tmp_path):
    settings = _test_settings(tmp_path)

    class _FakeMetric:
        def __init__(self, base: float) -> None:
            self.base = base

        async def ascore(self, **kwargs):
            # Give higher score when reranked context appears
            contexts = kwargs.get("retrieved_contexts", [])
            boost = 0.2 if contexts and "RERANKED" in contexts[0] else 0.0
            return SimpleNamespace(value=min(1.0, self.base + boost))

    evaluator = RagasEvaluator(
        settings=settings,
        context_recall=_FakeMetric(0.7),
        context_precision=_FakeMetric(0.65),
        faithfulness=_FakeMetric(0.8),
        answer_relevancy=_FakeMetric(0.75),
    )

    class _FakeRAGService:
        def ask(self, query: str, *, strategy: str, top_k: int) -> AnswerResponse:
            tag = "RERANKED" if strategy == "hybrid_rerank" else strategy.upper()
            return AnswerResponse(
                query=query,
                answer=f"基于 {tag} 的回答",
                citations=[],
                retrieved_contexts=[f"{tag} 上下文"],
            )

    samples = [
        EvalSample(
            sample_id="eval_001",
            question="XGBoost 与 GBDT 的区别？",
            ground_truth="XGBoost 使用二阶泰勒展开。",
            source_parent_id="p1",
            filename="ml.pdf",
        )
    ]

    runner = AblationRunner(
        settings=settings,
        rag_service=_FakeRAGService(),
        evaluator=evaluator,
    )
    report = runner.run(samples, strategies=("dense", "hybrid_rerank"), top_k=2, save_report=True)

    assert len(report.results) == 2
    assert report.results[0].strategy == "dense"
    assert report.results[1].strategy == "hybrid_rerank"
    assert report.results[1].context_recall > report.results[0].context_recall

    md_path = settings.eval_dir / "ablation_report.md"
    json_path = settings.eval_dir / "ablation_results.json"
    assert md_path.exists()
    assert json_path.exists()
    assert "| `hybrid_rerank` |" in md_path.read_text(encoding="utf-8")
