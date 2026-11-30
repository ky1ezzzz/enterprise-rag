"""RAGAS 0.4.x evaluator and 4-way retrieval ablation runner."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import instructor
from loguru import logger
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.evaluation.dataset_builder import EvalDatasetBuilder, EvalSample
from enterprise_rag.generation.generator import RAGService, RetrievalStrategy


class SampleScore(BaseModel):
    """Per-sample RAGAS scores and latency."""

    sample_id: str
    question: str
    answer: str
    retrieved_contexts: list[str]
    context_recall: float | None = None
    context_precision: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    latency_ms: float = 0.0


class StrategyEvalResult(BaseModel):
    """Aggregate RAGAS scores for one retrieval strategy."""

    strategy: str
    num_samples: int
    context_recall: float
    context_precision: float
    faithfulness: float
    answer_relevancy: float
    avg_latency_ms: float
    samples: list[SampleScore] = Field(default_factory=list)


class AblationReport(BaseModel):
    """Full ablation comparison across retrieval strategies."""

    dataset_size: int
    top_k: int
    results: list[StrategyEvalResult]

    def to_markdown(self) -> str:
        lines = [
            "# RAGAS 消融实验评测报告",
            "",
            f"- 评测集样本数：`{self.dataset_size}`",
            f"- 最终送入上下文数：`top_k={self.top_k}`",
            "",
            "| 检索策略 | Context Recall | Context Precision | Faithfulness | Answer Relevancy | 平均耗时 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in self.results:
            lines.append(
                f"| `{r.strategy}` | {r.context_recall:.4f} | {r.context_precision:.4f} | "
                f"{r.faithfulness:.4f} | {r.answer_relevancy:.4f} | {r.avg_latency_ms:.1f} |"
            )
        return "\n".join(lines)


def _mean_valid(values: Sequence[float | None]) -> float:
    valid = [v for v in values if v is not None and not math.isnan(v)]
    if not valid:
        return 0.0
    return round(sum(valid) / len(valid), 4)


class RagasEvaluator:
    """Evaluates QA outputs using modern `ragas.metrics.collections` scorers."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        context_recall: Any | None = None,
        context_precision: Any | None = None,
        faithfulness: Any | None = None,
        answer_relevancy: Any | None = None,
        max_concurrency: int = 3,
    ) -> None:
        self.settings = settings or get_settings()
        self.max_concurrency = max(1, max_concurrency)
        self._custom_metrics = (
            context_recall,
            context_precision,
            faithfulness,
            answer_relevancy,
        )

    def _build_metrics(self) -> tuple[Any, Any, Any, Any]:
        if all(m is not None for m in self._custom_metrics):
            return self._custom_metrics  # type: ignore[return-value]

        if not self.settings.llm_api_key or not self.settings.embedding_api_key:
            raise ValueError("Both LLM_API_KEY and EMBEDDING_API_KEY are required for RAGAS.")

        async_llm_client = AsyncOpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            timeout=90.0,
        )
        async_emb_client = AsyncOpenAI(
            api_key=self.settings.embedding_api_key,
            base_url=self.settings.embedding_base_url,
            timeout=60.0,
        )
        # Mode.JSON works reliably across DeepSeek / OpenAI-compatible endpoints.
        ragas_llm = llm_factory(
            self.settings.llm_model,
            provider="openai",
            client=async_llm_client,
            mode=instructor.Mode.JSON,
        )
        ragas_embeddings = RagasOpenAIEmbeddings(
            client=async_emb_client,
            model=self.settings.embedding_model,
        )

        return (
            self._custom_metrics[0] or ContextRecall(llm=ragas_llm),
            self._custom_metrics[1] or ContextPrecisionWithReference(llm=ragas_llm),
            self._custom_metrics[2] or Faithfulness(llm=ragas_llm),
            self._custom_metrics[3] or AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
        )

    @staticmethod
    async def _safe_score(coro, metric_name: str, sample_id: str) -> float | None:
        try:
            res = await coro
            val = float(res.value)
            return None if math.isnan(val) else val
        except Exception as exc:
            logger.warning("Metric '{}' failed on {}: {}", metric_name, sample_id, exc)
            return None

    async def ascore_samples(
        self,
        samples: Sequence[EvalSample],
        answers: Sequence[str],
        contexts_list: Sequence[list[str]],
        latencies_ms: Sequence[float],
    ) -> list[SampleScore]:
        """Score all samples concurrently within one event loop."""
        recall_m, precision_m, faith_m, rel_m = self._build_metrics()
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def score_one(
            sample: EvalSample,
            answer: str,
            contexts: list[str],
            latency_ms: float,
        ) -> SampleScore:
            async with semaphore:
                if not contexts:
                    return SampleScore(
                        sample_id=sample.sample_id,
                        question=sample.question,
                        answer=answer,
                        retrieved_contexts=[],
                        context_recall=0.0,
                        context_precision=0.0,
                        faithfulness=0.0,
                        answer_relevancy=0.0,
                        latency_ms=latency_ms,
                    )

                r_val, p_val, f_val, a_val = await asyncio.gather(
                    self._safe_score(
                        recall_m.ascore(
                            user_input=sample.question,
                            retrieved_contexts=contexts,
                            reference=sample.ground_truth,
                        ),
                        "context_recall",
                        sample.sample_id,
                    ),
                    self._safe_score(
                        precision_m.ascore(
                            user_input=sample.question,
                            reference=sample.ground_truth,
                            retrieved_contexts=contexts,
                        ),
                        "context_precision",
                        sample.sample_id,
                    ),
                    self._safe_score(
                        faith_m.ascore(
                            user_input=sample.question,
                            response=answer,
                            retrieved_contexts=contexts,
                        ),
                        "faithfulness",
                        sample.sample_id,
                    ),
                    self._safe_score(
                        rel_m.ascore(
                            user_input=sample.question,
                            response=answer,
                        ),
                        "answer_relevancy",
                        sample.sample_id,
                    ),
                )
                return SampleScore(
                    sample_id=sample.sample_id,
                    question=sample.question,
                    answer=answer,
                    retrieved_contexts=contexts,
                    context_recall=r_val,
                    context_precision=p_val,
                    faithfulness=f_val,
                    answer_relevancy=a_val,
                    latency_ms=round(latency_ms, 2),
                )

        tasks = [
            score_one(s, ans, ctx, lat)
            for s, ans, ctx, lat in zip(samples, answers, contexts_list, latencies_ms, strict=True)
        ]
        return list(await asyncio.gather(*tasks))

    def evaluate_strategy(
        self,
        strategy: str,
        samples: Sequence[EvalSample],
        answers: Sequence[str],
        contexts_list: Sequence[list[str]],
        latencies_ms: Sequence[float],
    ) -> StrategyEvalResult:
        """Compute aggregate RAGAS metrics for one strategy."""
        scored = asyncio.run(
            self.ascore_samples(samples, answers, contexts_list, latencies_ms)
        )
        return StrategyEvalResult(
            strategy=strategy,
            num_samples=len(scored),
            context_recall=_mean_valid([s.context_recall for s in scored]),
            context_precision=_mean_valid([s.context_precision for s in scored]),
            faithfulness=_mean_valid([s.faithfulness for s in scored]),
            answer_relevancy=_mean_valid([s.answer_relevancy for s in scored]),
            avg_latency_ms=round(
                sum(s.latency_ms for s in scored) / max(1, len(scored)), 1
            ),
            samples=scored,
        )


class AblationRunner:
    """Runs controlled ablation experiments across Dense, BM25, Hybrid, and Hybrid+Rerank."""

    DEFAULT_STRATEGIES: tuple[RetrievalStrategy, ...] = (
        "bm25",
        "dense",
        "hybrid",
        "hybrid_rerank",
    )

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        rag_service: RAGService | None = None,
        evaluator: RagasEvaluator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.rag_service = rag_service or RAGService(settings=self.settings)
        self.evaluator = evaluator or RagasEvaluator(settings=self.settings)

    def run(
        self,
        samples: Sequence[EvalSample],
        *,
        strategies: Sequence[RetrievalStrategy] = DEFAULT_STRATEGIES,
        top_k: int | None = None,
        save_report: bool = True,
    ) -> AblationReport:
        """Execute all retrieval strategies on the same dataset and compare RAGAS metrics."""
        eval_k = top_k or self.settings.rerank_top_n
        results: list[StrategyEvalResult] = []

        for strategy in strategies:
            logger.info("Running ablation strategy '{}' on {} samples (top_k={})...", strategy, len(samples), eval_k)
            answers: list[str] = []
            contexts_list: list[list[str]] = []
            latencies: list[float] = []

            for sample in samples:
                t0 = time.perf_counter()
                resp = self.rag_service.ask(sample.question, strategy=strategy, top_k=eval_k)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                answers.append(resp.answer)
                contexts_list.append(resp.retrieved_contexts)
                latencies.append(elapsed_ms)

            strategy_result = self.evaluator.evaluate_strategy(
                strategy=strategy,
                samples=samples,
                answers=answers,
                contexts_list=contexts_list,
                latencies_ms=latencies,
            )
            results.append(strategy_result)
            logger.info(
                "[{}] recall={:.4f}, precision={:.4f}, faithfulness={:.4f}, relevancy={:.4f}, latency={:.1f}ms",
                strategy,
                strategy_result.context_recall,
                strategy_result.context_precision,
                strategy_result.faithfulness,
                strategy_result.answer_relevancy,
                strategy_result.avg_latency_ms,
            )

        report = AblationReport(dataset_size=len(samples), top_k=eval_k, results=results)
        if save_report:
            self.save_report(report)
        return report

    def save_report(self, report: AblationReport) -> tuple[Path, Path]:
        """Persist JSON results and Markdown ablation table to `data/eval/`."""
        self.settings.eval_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.settings.eval_dir / "ablation_results.json"
        md_path = self.settings.eval_dir / "ablation_report.md"

        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(report.to_markdown(), encoding="utf-8")
        logger.info("Saved ablation report to {} and {}", json_path, md_path)
        return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation and ablation benchmark.")
    parser.add_argument("--num-samples", type=int, default=6, help="Number of QA samples to evaluate.")
    parser.add_argument("--top-k", type=int, default=3, help="Final retrieved parent contexts per query.")
    parser.add_argument("--force-dataset", action="store_true", help="Regenerate synthetic eval dataset.")
    parser.add_argument("--output-dir", type=Path, help="Write reports to this directory instead of the dataset directory.")
    args = parser.parse_args()

    settings = get_settings()
    builder = EvalDatasetBuilder(settings=settings)
    samples = builder.build_or_load(num_samples=args.num_samples, force=args.force_dataset)

    report_settings = settings.model_copy(update={"eval_dir": args.output_dir or settings.eval_dir})
    runner = AblationRunner(settings=report_settings)
    report = runner.run(samples, top_k=args.top_k, save_report=True)
    print("\n" + report.to_markdown())


if __name__ == "__main__":
    main()
