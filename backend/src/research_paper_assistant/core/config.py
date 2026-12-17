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
    # Upgrade I: one extra model call per quick answer checks each statement against
    # its cited passages; unsupported statements are dropped and listed as not verified.
    answer_support_check: bool = True
    generation_context_tokens: int = Field(default=16384, ge=4096)
    ollama_embedding_model: str = "qwen3-embedding:0.6b"

    # Hosted models (Upgrade H). "ollama" keeps everything on this machine;
    # "openai" sends answers and embeddings to any OpenAI-compatible API (for
    # example Google Gemini). A different embedding model needs its own
    # QDRANT_COLLECTION and EMBEDDING_DIMENSIONS.
    model_provider: Literal["ollama", "openai"] = "ollama"
    openai_base_url: str = ""
    openai_api_key: SecretStr | None = Field(default=None, repr=False)
    openai_generation_model: str = ""
    openai_embedding_model: str = ""
    # Ask the API for EMBEDDING_DIMENSIONS-sized vectors; leave off if it rejects this.
    openai_send_dimensions: bool = False
    openai_structured_output: Literal["json_schema", "json_mode"] = "json_schema"
    # Answers generated at once; a hosted API does not need the local one-at-a-time lock.
    openai_max_concurrency: int = Field(default=4, ge=1, le=64)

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

    # Observability (Upgrade G). Tracing is off until both Langfuse keys are set;
    # request metrics and feedback are always stored in the local database.
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr | None = Field(default=None, repr=False)
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_project_id: str = ""
    # Replace questions, prompts, excerpts and answers with "[masked]" in traces.
    langfuse_mask_content: bool = False
    langfuse_flush_interval_seconds: float = Field(default=5.0, gt=0, le=300)
    # Actual price of the models you run, USD per million tokens (0 for local Ollama).
    cost_input_per_mtok: float = Field(default=0.0, ge=0)
    cost_output_per_mtok: float = Field(default=0.0, ge=0)
    # Optional hosted-model prices for an "if this ran on <label>" estimate.
    estimate_label: str = ""
    estimate_input_per_mtok: float | None = Field(default=None, ge=0)
    estimate_output_per_mtok: float | None = Field(default=None, ge=0)
    # Public demo (Upgrade H). Visitors can ask questions over a fixed library but
    # cannot upload, retry, delete or list other visitors' requests. Those stay
    # available to requests carrying "Authorization: Bearer <ADMIN_TOKEN>"; with no
    # token set they are off entirely.
    demo_mode: bool = False
    admin_token: SecretStr | None = Field(default=None, repr=False)
    # Public demo: papers a visitor may select for one question (20 without the demo).
    demo_max_selected_papers: int = Field(default=5, ge=1, le=20)
    # Request limits; see api/rate_limit.py. An answer or search costs 1 unit.
    rate_limit_enabled: bool = False
    rate_limit_per_hour: int = Field(default=20, ge=1)
    rate_limit_per_day: int = Field(default=300, ge=1)
    rate_limit_agent_cost: int = Field(default=10, ge=1)
    # arXiv paper finder (change request 2): search arXiv for a question, load chosen papers.
    arxiv_finder_enabled: bool = True
    arxiv_api_url: str = "https://export.arxiv.org/api/query"
    arxiv_site_url: str = "https://arxiv.org"
    # arXiv asks automated clients for one request every 3 seconds, one at a time.
    arxiv_request_interval_seconds: float = Field(default=3.0, ge=0, le=60)
    arxiv_results_per_query: int = Field(default=30, ge=5, le=100)
    arxiv_wanted: int = Field(default=10, ge=1, le=30)
    arxiv_max_shown: int = Field(default=30, ge=1, le=100)
    arxiv_max_rounds: int = Field(default=5, ge=1, le=6)
    # Meaning score (cosine similarity) a paper needs to count as a close match. The
    # scale depends on the embedding model; empty means the default for the provider.
    arxiv_min_score: float | None = Field(default=None, ge=-1, le=1)
    arxiv_max_per_load: int = Field(default=10, ge=1, le=30)
    # Public demo: papers per load, units per paper (a finder search is 1 unit), the
    # most visitor-loaded papers kept, and days after which an unused one is removed.
    arxiv_demo_max_per_load: int = Field(default=5, ge=1, le=30)
    arxiv_demo_paper_units: int = Field(default=2, ge=0, le=50)
    arxiv_demo_max_added: int = Field(default=100, ge=1)
    arxiv_demo_unused_days: int = Field(default=14, ge=1)
    # Proxies in front of the API that append to X-Forwarded-For (0: use the peer).
    forwarded_hops: int = Field(default=0, ge=0, le=5)

    log_format: Literal["text", "json"] = "text"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @property
    def tracing_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def agent_resolved_model(self) -> str:
        return self.agent_model or self.ollama_generation_model

    @property
    def hosted_models(self) -> bool:
        return self.model_provider == "openai"

    @property
    def generation_model(self) -> str:
        return self.openai_generation_model if self.hosted_models else self.ollama_generation_model

    @property
    def arxiv_close_match(self) -> float:
        """Minimum meaning score for a close match; to be checked against real scores."""

        if self.arxiv_min_score is not None:
            return self.arxiv_min_score
        return 0.65 if self.hosted_models else 0.45

    @property
    def embedding_model(self) -> str:
        return self.openai_embedding_model if self.hosted_models else self.ollama_embedding_model

    @model_validator(mode="after")
    def validate_hosted_models(self) -> Self:
        if not self.hosted_models:
            return self
        missing = [
            name
            for name, value in (
                ("OPENAI_BASE_URL", self.openai_base_url),
                ("OPENAI_GENERATION_MODEL", self.openai_generation_model),
                ("OPENAI_EMBEDDING_MODEL", self.openai_embedding_model),
            )
            if not value
        ]
        if missing:
            raise ValueError(f"MODEL_PROVIDER=openai requires {', '.join(missing)}")
        # An agent on the same hosted API needs no second copy of its settings.
        if self.agent_provider == "openai":
            self.agent_base_url = self.agent_base_url or self.openai_base_url
            self.agent_model = self.agent_model or self.openai_generation_model
            self.agent_api_key = self.agent_api_key or self.openai_api_key
            if "agent_structured_output" not in self.model_fields_set:
                self.agent_structured_output = self.openai_structured_output
        return self

    @model_validator(mode="after")
    def validate_agent_options(self) -> Self:
        incomplete = not self.agent_base_url or not self.agent_model
        if self.agent_enabled and self.agent_provider == "openai" and incomplete:
            raise ValueError("AGENT_PROVIDER=openai requires AGENT_BASE_URL and AGENT_MODEL")
        return self

    @model_validator(mode="after")
    def validate_observability_options(self) -> Self:
        if bool(self.langfuse_public_key) != bool(self.langfuse_secret_key):
            raise ValueError("Set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, or neither")
        if (self.estimate_input_per_mtok is None) != (self.estimate_output_per_mtok is None):
            raise ValueError(
                "Set both ESTIMATE_INPUT_PER_MTOK and ESTIMATE_OUTPUT_PER_MTOK, or neither"
            )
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
