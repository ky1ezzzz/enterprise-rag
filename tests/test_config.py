from enterprise_rag.config import Settings
from enterprise_rag.schemas import ChildChunk, ParentChunk, ParsedDocument


def test_settings_defaults_and_directories(tmp_path):
    settings = Settings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        parsed_dir=tmp_path / "data" / "parsed",
        storage_dir=tmp_path / "data" / "storage",
        eval_dir=tmp_path / "data" / "eval",
    )
    settings.ensure_directories()

    assert settings.raw_dir.exists()
    assert settings.parsed_dir.exists()
    assert settings.storage_dir.exists()
    assert settings.eval_dir.exists()
    assert settings.rrf_k == 60
    assert settings.parent_chunk_size > settings.child_chunk_size


def test_domain_schemas_roundtrip():
    doc = ParsedDocument(
        doc_id="doc-001",
        filename="employee_handbook.pdf",
        source_path="data/raw/employee_handbook.pdf",
        file_type=".pdf",
        markdown_text="# 第一章 考勤制度\n\n员工需在 9:30 前打卡。",
    )
    parent = ParentChunk(
        parent_id="p-001",
        doc_id=doc.doc_id,
        filename=doc.filename,
        heading_path=["第一章 考勤制度"],
        content="员工需在 9:30 前打卡。",
        token_count=12,
    )
    child = ChildChunk(
        chunk_id="c-001",
        parent_id=parent.parent_id,
        doc_id=doc.doc_id,
        filename=doc.filename,
        heading_path=parent.heading_path,
        content="员工需在 9:30 前打卡。",
        token_count=12,
    )

    assert child.parent_id == parent.parent_id
    assert child.doc_id == doc.doc_id
