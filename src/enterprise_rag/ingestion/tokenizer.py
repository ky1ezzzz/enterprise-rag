"""Jieba search-mode tokenization for OpenSearch BM25."""

import re
from collections.abc import Sequence

import jieba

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
