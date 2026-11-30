from enterprise_rag.config import Settings
from enterprise_rag.ingestion.chunker import (
    ParentChildChunker,
    TokenCounter,
    parse_atomic_blocks,
    split_oversized_table,
)
from enterprise_rag.ingestion.parser import split_markdown_into_sections
from enterprise_rag.schemas import ParsedDocument


def _test_settings(tmp_path, parent_size=400, child_size=120, overlap=20) -> Settings:
    settings = Settings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        parsed_dir=tmp_path / "data" / "parsed",
        storage_dir=tmp_path / "data" / "storage",
        eval_dir=tmp_path / "data" / "eval",
        parent_chunk_size=parent_size,
        child_chunk_size=child_size,
        child_chunk_overlap=overlap,
    )
    settings.ensure_directories()
    return settings


def test_parse_atomic_blocks_preserves_tables_and_code():
    md = """介绍段落。

| 算法 | 损失函数 |
| --- | --- |
| RF | 基尼系数 |
| XGBoost | 二阶泰勒 |

```python
def rrf(rank, k=60):
    return 1.0 / (k + rank)
```

结束段落。"""

    blocks = parse_atomic_blocks(md)
    assert [b.kind for b in blocks] == ["paragraph", "table", "code", "paragraph"]
    assert "| XGBoost | 二阶泰勒 |" in blocks[1].text
    assert "def rrf" in blocks[2].text


def test_split_oversized_table_repeats_header():
    rows = ["| 编号 | 说明 |", "| --- | --- |"] + [
        f"| {i} | 这是第 {i} 行非常长的企业规章制度说明内容 |" for i in range(1, 15)
    ]
    table = "\n".join(rows)
    pieces = split_oversized_table(table, max_tokens=120, counter=TokenCounter())

    assert len(pieces) > 1
    for piece in pieces:
        lines = piece.splitlines()
        assert lines[0] == "| 编号 | 说明 |"
        assert lines[1] == "| --- | --- |"


def test_parent_child_chunker_merges_empty_headings_and_links_ids(tmp_path):
    md = """## 机器学习

## 1. 回归与分类的区别

分类输出离散类别，回归输出连续数值。

## 2. 随机森林和GBDT的区别

随机森林基于 Bagging 并行训练，GBDT 基于 Boosting 串行拟合残差。"""

    sections = split_markdown_into_sections(md)
    doc = ParsedDocument(
        doc_id="doc123",
        filename="ml_notes.pdf",
        source_path="data/raw/ml_notes.pdf",
        file_type=".pdf",
        markdown_text=md,
        sections=sections,
    )

    settings = _test_settings(tmp_path, parent_size=500, child_size=120, overlap=20)
    chunker = ParentChildChunker(settings=settings)
    parents, children = chunker.chunk_document(doc)

    assert len(parents) == 1
    assert "机器学习" in parents[0].heading_path
    assert len(children) >= 1
    for child in children:
        assert child.parent_id == parents[0].parent_id
        assert child.content.startswith("[文档: ml_notes.pdf | 章节:")
