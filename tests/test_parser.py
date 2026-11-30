from enterprise_rag.config import Settings
from enterprise_rag.ingestion.parser import (
    EnterpriseDocumentParser,
    clean_markdown,
    compute_doc_id,
    split_markdown_into_sections,
)


def _test_settings(tmp_path) -> Settings:
    settings = Settings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        parsed_dir=tmp_path / "data" / "parsed",
        storage_dir=tmp_path / "data" / "storage",
        eval_dir=tmp_path / "data" / "eval",
    )
    settings.ensure_directories()
    return settings


def test_split_markdown_into_sections_tracks_hierarchy_and_code_fences():
    md = """文档前置说明。

# 第一章 总则

总则内容。

```python
# 代码中的注释不能被当作标题
print("hello")
```

## 1.1 考勤与假期

| 假期类型 | 天数 |
| --- | --- |
| 年假 | 5天 |

# 第二章 报销流程

报销说明。
"""
    sections = split_markdown_into_sections(
        md, heading_pages={"1.1 考勤与假期": [2, 3]}
    )

    assert len(sections) == 4
    assert sections[0].heading_path == []
    assert sections[0].content == "文档前置说明。"

    assert sections[1].title == "第一章 总则"
    assert sections[1].heading_path == ["第一章 总则"]
    assert "# 代码中的注释不能被当作标题" in sections[1].content

    assert sections[2].title == "1.1 考勤与假期"
    assert sections[2].heading_path == ["第一章 总则", "1.1 考勤与假期"]
    assert sections[2].has_table is True
    assert sections[2].page_numbers == [2, 3]

    assert sections[3].title == "第二章 报销流程"
    assert sections[3].heading_path == ["第二章 报销流程"]


def test_parser_persists_and_caches_text_and_markdown_files(tmp_path):
    settings = _test_settings(tmp_path)
    sample_md = settings.raw_dir / "guide.md"
    sample_md.write_text("# 标题A\n\n正文内容。\n\n## 子标题B\n\n细节说明。", encoding="utf-8")

    parser = EnterpriseDocumentParser(settings=settings)
    parsed = parser.parse_file(sample_md)

    assert parsed.doc_id == compute_doc_id(sample_md)
    assert len(parsed.sections) == 2
    assert parsed.sections[1].heading_path == ["标题A", "子标题B"]

    cached_json = list(settings.parsed_dir.glob("*.json"))
    cached_md = list(settings.parsed_dir.glob("*.md"))
    assert len(cached_json) == 1
    assert len(cached_md) == 1

    # Second call hits cache cleanly
    parsed_again = parser.parse_file(sample_md)
    assert parsed_again.doc_id == parsed.doc_id
    assert parsed_again.markdown_text == parsed.markdown_text


def test_clean_markdown_removes_image_placeholders_and_noise():
    raw = (
        "# 标题\n\n<!-- image -->\n\n页眉噪声\n\n"
        "网站导航栏噪声\n\n正文一。\n\n网站导航栏噪声\n\n正文二。\n\n网站导航栏噪声\n\n正文三。   \n"
    )
    cleaned = clean_markdown(raw, noise_patterns=[r"^页眉噪声$"])
    assert "<!-- image -->" not in cleaned
    assert "页眉噪声" not in cleaned
    assert "网站导航栏噪声" not in cleaned
    assert "正文一。" in cleaned and "正文三。" in cleaned
