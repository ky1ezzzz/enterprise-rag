"""Centralized typed configuration using Pydantic Settings."""

from pathlib import Path
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    parsed_dir: Path = PROJECT_ROOT / "data" / "parsed"
    storage_dir: Path = PROJECT_ROOT / "data" / "storage"
    eval_dir: Path = PROJECT_ROOT / "data" / "eval"

    # LLM
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # Embedding
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = Field(default=1024, gt=0)
    embedding_batch_size: int = Field(default=32, gt=0)

    # Reranker
    rerank_base_url: str = "https://api.siliconflow.cn/v1/rerank"
    rerank_api_key: str = ""
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_top_n: int = Field(default=5, gt=0)

    # OpenSearch
    opensearch_url: str = "http://127.0.0.1:9200"
    opensearch_index: str = Field(default="enterprise-kb", pattern=r"^[a-z0-9][a-z0-9_-]*$")
    opensearch_username: str = ""
    opensearch_password: str = ""

    # Chunking & Hybrid Retrieval
    parent_chunk_size: int = Field(default=1200, gt=0)
    child_chunk_size: int = Field(default=300, gt=0)
    child_chunk_overlap: int = Field(default=50, ge=0)
    dense_top_k: int = Field(default=20, gt=0)
    bm25_top_k: int = Field(default=20, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    rrf_top_n: int = Field(default=20, gt=0)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for path in (self.raw_dir, self.parsed_dir, self.storage_dir, self.eval_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance and ensure data directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings
