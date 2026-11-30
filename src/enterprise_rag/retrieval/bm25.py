"""Chinese BM25 sparse retrieval index with Jieba search-mode tokenization and persistence."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import jieba
from loguru import logger
from rank_bm25 import BM25Okapi

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.schemas import ChildChunk, RetrievedChunk

_DEFAULT_DOMAIN_TERMS = (
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "GBDT",
    "RandomForest",
    "Adaboost",
    "Transformer",
    "Self-Attention",
    "Multi-Head",
    "LayerNorm",
    "BatchNorm",
    "ResNet",
    "LoRA",
    "QLoRA",
    "RAG",
    "RAGAS",
    "BM25",
    "RRF",
    "Qdrant",
    "Milvus",
    "FAISS",
    "Docling",
    "k-means",
    "TF-IDF",
    "F1-score",
    "AUC",
    "ROC",
    "PCA",
    "SVD",
    "LSTM",
    "GRU",
    "AdamW",
    "Cross-Encoder",
    "bge-m3",
)

_STOPWORDS = frozenset(
    {
        "的", "了", "和", "是", "在", "有", "与", "及", "或", "等", "中", "对", "为", "被",
        "将", "把", "从", "向", "到", "由", "而", "但", "并", "且", "也", "都", "就", "还",
        "这", "那", "其", "之", "于", "上", "下", "吗", "呢", "啊", "吧", "么", "什么",
        "如何", "怎么", "为什么", "哪些", "哪个", "可以", "进行", "通过", "使用", "一个",
        "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and", "or",
        "in", "on", "for", "with", "as", "by", "at", "from", "that", "this", "it",
    }
)

_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)


class ChineseTokenizer:
    """Jieba search-mode tokenizer preserving technical terms and filtering stopwords."""

    def __init__(self, domain_terms: Sequence[str] = _DEFAULT_DOMAIN_TERMS) -> None:
        for term in domain_terms:
            jieba.add_word(term)
            jieba.add_word(term.lower())

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        raw_tokens = jieba.cut_for_search(text)
        tokens: list[str] = []
        for tok in raw_tokens:
            cleaned = tok.strip().lower()
            if not cleaned or _PUNCT_ONLY_RE.match(cleaned):
                continue
            if cleaned in _STOPWORDS:
                continue
            tokens.append(cleaned)
        return tokens


class ChineseBM25Index:
    """Persistent BM25Okapi index over ChildChunks supporting metadata filtering."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        index_path: Path | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: ChineseTokenizer | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.index_path = index_path or (self.settings.storage_dir / "bm25_index.json")
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer or ChineseTokenizer()

        self._records: list[dict[str, Any]] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def size(self) -> int:
        return len(self._records)

    def build(self, chunks: Sequence[ChildChunk], *, persist: bool = True) -> int:
        """Build BM25 index from ChildChunks and optionally save to disk."""
        self._records = []
        self._tokenized_corpus = []

        for chunk in chunks:
            tokens = self.tokenizer.tokenize(chunk.content)
            self._tokenized_corpus.append(tokens)
            self._records.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "parent_id": chunk.parent_id,
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "heading_path": chunk.heading_path,
                    "content": chunk.content,
                    "token_count": chunk.token_count,
                    "page_numbers": chunk.metadata.get("page_numbers", []),
                    "has_table": bool(chunk.metadata.get("has_table", False)),
                }
            )

        self._bm25 = (
            BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b)
            if self._tokenized_corpus
            else None
        )

        if persist:
            self.save()
        logger.info("Built Chinese BM25 index with {} chunks (k1={}, b={})", len(self._records), self.k1, self.b)
        return len(self._records)

    def save(self) -> Path:
        """Persist tokenized corpus and chunk metadata as JSON."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "records": self._records,
            "tokenized_corpus": self._tokenized_corpus,
        }
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return self.index_path

    def load(self) -> bool:
        """Load persisted BM25 index from disk. Returns False if missing."""
        if not self.index_path.exists():
            return False
        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.k1 = float(payload.get("k1", self.k1))
        self.b = float(payload.get("b", self.b))
        self._records = list(payload.get("records", []))
        self._tokenized_corpus = list(payload.get("tokenized_corpus", []))
        self._bm25 = (
            BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b)
            if self._tokenized_corpus
            else None
        )
        logger.debug("Loaded BM25 index ({} chunks) from {}", len(self._records), self.index_path)
        return True

    def _ensure_loaded(self) -> None:
        if self._bm25 is None and self.index_path.exists():
            self.load()

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        doc_id: str | None = None,
        filename: str | None = None,
        has_table: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Search chunks using BM25 with optional metadata filters."""
        self._ensure_loaded()
        if self._bm25 is None or not self._records:
            return []

        query_tokens = self.tokenizer.tokenize(query)
        if not query_tokens:
            return []

        limit = top_k or self.settings.bm25_top_k
        scores = self._bm25.get_scores(query_tokens)

        scored_indices: list[tuple[int, float]] = []
        for idx, score in enumerate(scores):
            if score <= 0.0:
                continue
            rec = self._records[idx]
            if doc_id and rec["doc_id"] != doc_id:
                continue
            if filename and rec["filename"] != filename:
                continue
            if has_table is not None and rec["has_table"] != has_table:
                continue
            scored_indices.append((idx, float(score)))

        scored_indices.sort(key=lambda item: item[1], reverse=True)

        results: list[RetrievedChunk] = []
        for idx, score in scored_indices[:limit]:
            rec = self._records[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=rec["chunk_id"],
                    parent_id=rec["parent_id"],
                    doc_id=rec["doc_id"],
                    filename=rec["filename"],
                    heading_path=list(rec.get("heading_path", [])),
                    child_content=rec["content"],
                    score=score,
                    source="bm25",
                    metadata={
                        "page_numbers": rec.get("page_numbers", []),
                        "has_table": rec.get("has_table", False),
                        "token_count": rec.get("token_count", 0),
                        "query_tokens": query_tokens,
                    },
                )
            )
        return results
