"""Synthetic golden QA evaluation dataset builder grounded in indexed ParentChunks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from loguru import logger
from openai import OpenAI
from pydantic import BaseModel, Field

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.ingestion.vector_store import ParentStore
from enterprise_rag.schemas import ParentChunk

QuestionCategory = Literal["concept_comparison", "detail_lookup", "mechanism"]


class EvalSample(BaseModel):
    """A single ground-truth evaluation sample for RAGAS benchmarking."""

    sample_id: str
    question: str
    ground_truth: str
    source_parent_id: str
    filename: str
    category: QuestionCategory = "mechanism"


_SYNTHESIS_PROMPT = """你是一位资深的算法架构师与评测集设计专家。请根据下方提供的知识库文档片段，设计 1 道高质量的中文评测问答对。

要求：
1. 问题必须是具体的技术或业务细节问题（优先考察：概念对比、核心原理推导、关键参数/步骤或适用场景），禁止提问“这段话标题是什么”等空洞问题。
2. 问题必须能完全由下方参考片段作答，不要引入片段外的前提。
3. 标准答案（ground_truth）要准确、完整、精炼（2~4 句话），严格忠于参考片段。
4. 仅输出 JSON 对象，格式如下：
{
  "question": "...",
  "ground_truth": "...",
  "category": "concept_comparison | detail_lookup | mechanism"
}"""


def _evenly_sample(items: list[ParentChunk], count: int) -> list[ParentChunk]:
    """Pick `count` evenly spaced items across the corpus for broad topic coverage."""
    if count >= len(items):
        return list(items)
    if count <= 0:
        return []
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


class EvalDatasetBuilder:
    """Synthesizes and persists a golden evaluation dataset under `data/eval/`."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        parent_store: ParentStore | None = None,
        sync_client: OpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.parent_store = parent_store or ParentStore(settings=self.settings)
        if sync_client is None and not self.settings.llm_api_key:
            raise ValueError("LLM_API_KEY is empty. Please configure it in .env.")
        self._client = sync_client or OpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            timeout=60.0,
        )

    def _load_all_parents(self) -> list[ParentChunk]:
        parents_json = self.settings.storage_dir / "parents.json"
        if parents_json.exists():
            raw = json.loads(parents_json.read_text(encoding="utf-8"))
            return [ParentChunk(**item) for item in raw]
        raise FileNotFoundError(
            f"No parents found at {parents_json}. Run ingestion pipeline first."
        )

    def _synthesize_one(self, parent: ParentChunk, idx: int) -> EvalSample | None:
        heading = " > ".join(parent.heading_path) if parent.heading_path else "正文"
        user_msg = (
            f"文档来源：{parent.filename} | 章节：{heading}\n\n"
            f"参考片段：\n{parent.content[:3000]}"
        )
        resp = self._client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYNTHESIS_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        raw_text = (resp.choices[0].message.content or "").strip()
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            logger.warning("Failed to parse JSON for parent {}: {}", parent.parent_id, exc)
            return None

        question = str(data.get("question", "")).strip()
        ground_truth = str(data.get("ground_truth", "")).strip()
        category = str(data.get("category", "mechanism")).strip()
        if category not in ("concept_comparison", "detail_lookup", "mechanism"):
            category = "mechanism"

        if not question or not ground_truth:
            return None

        return EvalSample(
            sample_id=f"eval_{idx:03d}",
            question=question,
            ground_truth=ground_truth,
            source_parent_id=parent.parent_id,
            filename=parent.filename,
            category=category,  # type: ignore[arg-type]
        )

    def build_or_load(
        self,
        *,
        num_samples: int = 8,
        output_path: Path | None = None,
        force: bool = False,
    ) -> list[EvalSample]:
        """Load cached evaluation dataset or synthesize a new one from ParentChunks."""
        target = output_path or (self.settings.eval_dir / "eval_dataset.json")
        if not force and target.exists():
            raw = json.loads(target.read_text(encoding="utf-8"))
            samples = [EvalSample(**item) for item in raw]
            logger.info("Loaded {} evaluation samples from {}", len(samples), target)
            return samples

        parents = self._load_all_parents()
        selected = _evenly_sample(parents, num_samples)
        samples: list[EvalSample] = []

        for idx, parent in enumerate(selected, start=1):
            sample = self._synthesize_one(parent, idx)
            if sample is not None:
                samples.append(sample)
                logger.info("Synthesized [{}]: {}", sample.sample_id, sample.question)

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps([s.model_dump() for s in samples], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Saved {} evaluation samples to {}", len(samples), target)
        return samples
