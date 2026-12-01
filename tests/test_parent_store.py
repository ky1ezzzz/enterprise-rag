from types import SimpleNamespace
import pytest

from enterprise_rag.config import Settings
from enterprise_rag.ingestion.embedder import EmbeddingClient
from enterprise_rag.ingestion.parent_store import ParentStore
from enterprise_rag.schemas import ParentChunk


def _test_settings(tmp_path, dim=4, batch_size=2) -> Settings:
    settings = Settings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        parsed_dir=tmp_path / "data" / "parsed",
        storage_dir=tmp_path / "data" / "storage",
        eval_dir=tmp_path / "data" / "eval",
        embedding_api_key="dummy-key",
        embedding_dim=dim,
        embedding_batch_size=batch_size,
    )
    settings.ensure_directories()
    return settings


class _FakeEmbeddingsAPI:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    async def create(self, model: str, input: list[str]):
        self.calls.append(input)
        # Return items in reverse order to verify `index` reordering works.
        data = [
            SimpleNamespace(index=i, embedding=[float(len(text))] * self.dim)
            for i, text in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(data)))


@pytest.mark.asyncio
async def test_embedding_client_batches_orders_and_validates_dim(tmp_path):
    settings = _test_settings(tmp_path, dim=4, batch_size=2)
    fake_api = _FakeEmbeddingsAPI(dim=4)
    fake_client = SimpleNamespace(embeddings=fake_api)

    client = EmbeddingClient(settings=settings, client=fake_client, max_concurrency=2)
    vectors = await client.aembed_texts(["a", "bb", "ccc", "dddd", "eeeee"])

    assert len(fake_api.calls) == 3
    assert len(vectors) == 5
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]


@pytest.mark.asyncio
async def test_embedding_client_rejects_wrong_dimension(tmp_path):
    settings = _test_settings(tmp_path, dim=8, batch_size=2)
    fake_client = SimpleNamespace(embeddings=_FakeEmbeddingsAPI(dim=4))
    client = EmbeddingClient(settings=settings, client=fake_client)

    with pytest.raises(ValueError, match="dimension mismatch"):
        await client.aembed_texts(["hello"])


def test_parent_store_sqlite_crud(tmp_path):
    store = ParentStore(db_path=tmp_path / "parent_store.db")
    p1 = ParentChunk(
        parent_id="doc1_p0001",
        doc_id="doc1",
        filename="a.pdf",
        heading_path=["第一章"],
        content="父块内容1",
        token_count=10,
    )
    p2 = ParentChunk(
        parent_id="doc2_p0001",
        doc_id="doc2",
        filename="b.pdf",
        heading_path=["第二章"],
        content="父块内容2",
        token_count=12,
    )
    assert store.upsert_parents([p1, p2]) == 2
    assert store.count() == 2

    fetched = store.get_parents(["doc1_p0001", "missing"])
    assert list(fetched.keys()) == ["doc1_p0001"]
    assert fetched["doc1_p0001"].content == "父块内容1"

    assert store.delete_by_doc_id("doc1") == 1
    assert store.count() == 1
