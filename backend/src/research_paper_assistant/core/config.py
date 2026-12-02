"""Environment-based application settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated runtime configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Research Paper Assistant"
    app_version: str = "0.1.0"
    app_env: Literal["development", "test", "production"] = "development"
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8000, ge=1, le=65535)
    api_prefix: str = "/api/v1"

    database_url: str = "sqlite+aiosqlite:///./data/research_paper_assistant.db"
    paper_storage_path: Path = Path("./data/papers")
    max_pdf_size_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    qdrant_url: str = "http://127.0.0.1:6333"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_generation_model: str = "gemma4:12b"
    generation_timeout_seconds: float = Field(default=120, gt=0, le=600)
    generation_context_tokens: int = Field(default=16384, ge=4096)
    ollama_embedding_model: str = "qwen3-embedding:0.6b"
    embedding_dimensions: int = Field(default=1024, ge=1)
    embedding_batch_size: int = Field(default=16, ge=1, le=128)
    indexing_timeout_seconds: float = Field(default=120.0, gt=0, le=600)
    qdrant_collection: str = Field(
        default="paper_chunks_qwen3_0_6b_v1", pattern=r"^[a-zA-Z0-9_-]+$"
    )
    chunk_tokens: int = Field(default=700, ge=1, le=8000)
    chunk_overlap_tokens: int = Field(default=100, ge=0)
    ingestion_poll_seconds: float = Field(default=1.0, gt=0, le=60)
    retrieval_debug_enabled: bool = False

    # Retrieval-quality options (Upgrade D). Defaults reproduce the original
    # pipeline exactly, so each option can be measured against that baseline.
    # Changing index_schema, chunking_strategy or chunk_tokenizer changes what is
    # stored: use a new QDRANT_COLLECTION and set REINDEX_ON_START once.
    index_schema: Literal["dense", "hybrid"] = "dense"
    retrieval_mode: Literal["dense", "hybrid"] = "dense"
    retrieval_candidates: int = Field(default=20, ge=1, le=100)
    chunking_strategy: Literal["page", "section"] = "page"
    chunk_tokenizer: str = Field(default="estimate", min_length=1)
    references_weight: float = Field(default=1.0, gt=0, le=1)
    reranker_enabled: bool = False
    reranker_url: str = "http://127.0.0.1:8081"
    reranker_candidates: int = Field(default=20, ge=1, le=100)
    reranker_batch_size: int = Field(default=32, ge=1, le=256)
    reindex_on_start: bool = False
    retrieval_timeout_seconds: float = Field(default=30, gt=0, le=300)

    # Agentic comparison and literature review (Upgrade E). Off by default: the
    # /agent routes are not mounted and the existing /answers path is unchanged.
    agent_enabled: bool = False
    agent_provider: Literal["ollama", "openai"] = "ollama"
    # Empty means the generation model (Ollama) or must be set (OpenAI-compatible).
    agent_model: str = ""
    agent_base_url: str = ""
    agent_api_key: SecretStr | None = None
    agent_structured_output: Literal["json_schema", "json_mode"] = "json_schema"
    agent_temperature: float = Field(default=0, ge=0, le=2)
    agent_max_steps: int = Field(default=60, ge=4, le=200)
    agent_max_tool_calls: int = Field(default=12, ge=1, le=100)
    agent_max_verify_rounds: int = Field(default=3, ge=1, le=5)
    agent_token_budget: int = Field(default=120_000, ge=1_000, le=5_000_000)
    agent_timeout_seconds: float = Field(default=600, gt=0, le=3600)
    agent_call_timeout_seconds: float = Field(default=180, gt=0, le=600)
    agent_checkpoint_path: Path = Path("./data/agent_checkpoints.db")

    @property
    def agent_resolved_model(self) -> str:
        return self.agent_model or self.ollama_generation_model

    @model_validator(mode="after")
    def validate_agent_options(self) -> Self:
        incomplete = not self.agent_base_url or not self.agent_model
        if self.agent_enabled and self.agent_provider == "openai" and incomplete:
            raise ValueError("AGENT_PROVIDER=openai requires AGENT_BASE_URL and AGENT_MODEL")
        return self

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> Self:
        if self.chunk_overlap_tokens >= self.chunk_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_TOKENS")
        return self

    @model_validator(mode="after")
    def validate_retrieval_options(self) -> Self:
        if self.retrieval_mode == "hybrid" and self.index_schema != "hybrid":
            raise ValueError("RETRIEVAL_MODE=hybrid requires INDEX_SCHEMA=hybrid")
        if self.reranker_candidates > self.retrieval_candidates:
            raise ValueError("RERANKER_CANDIDATES must not exceed RETRIEVAL_CANDIDATES")
        return self

    health_timeout_seconds: float = Field(default=3.0, gt=0, le=30)
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""

    return Settings()
