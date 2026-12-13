"""Application settings loaded from environment variables (ARXIVLM_ prefix)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for arxivLM (D1-D3, S1-S3)."""

    model_config = SettingsConfigDict(
        env_prefix="ARXIVLM_",
        env_file=".env",
        env_file_encoding="utf-8",
        populate_by_name=True,
        extra="ignore",
    )

    # D2: Single-user local bind (no auth)
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    json_logs: bool = True

    # Database
    database_url: str = "postgresql+asyncpg://arxivlm:arxivlm@127.0.0.1:5432/arxivlm"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_echo: bool = False

    # Polite-pool contact & external API keys
    contact_email: str = "arxivlm@localhost"
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "ARXIVLM_GEMINI_API_KEY",
            "GEMINI_API_KEY",
            "gemini_api_key",
        ),
    )
    openalex_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "ARXIVLM_OPENALEX_API_KEY",
            "OPENALEX_API_KEY",
            "openalex_api_key",
        ),
    )
    s2_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "ARXIVLM_S2_API_KEY",
            "S2_API_KEY",
            "s2_api_key",
        ),
    )
    ncbi_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "ARXIVLM_NCBI_API_KEY",
            "NCBI_API_KEY",
            "ncbi_api_key",
        ),
    )

    # D1: Gemini models via LiteLLM
    llm_planner_model: str = "gemini/gemini-2.5-flash"
    llm_answer_model: str = "gemini/gemini-2.5-pro"

    # D3: Dataset cap, crawl budget, and RAG context sizing
    max_papers: int = Field(default=10000, ge=1, le=10000)
    crawl_budget_factor: float = Field(default=1.5, gt=0.0)
    rag_top_k: int = Field(default=150, ge=1)

    # S3: Gemini cost guardrails
    llm_max_tokens_per_query: int = Field(default=200000, ge=1)
    llm_max_cost_usd_per_query: float = Field(default=0.50, gt=0.0)
    llm_daily_budget_usd: float = Field(default=5.00, gt=0.0)
    planner_fallback_on_budget: bool = True

    # Embeddings & optional cross-encoder reranker (fastembed ONNX)
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384
    embedding_batch_size: int = Field(default=128, ge=1)
    model_cache_dir: str = "data/models"
    reranker_enabled: bool = False
    reranker_model: str = "jinaai/jina-reranker-v2-base-multilingual"
    reranker_top_k: int = Field(default=200, ge=1)

    # Local-first coverage, hybrid retrieval, and dataset exports
    cache_ttl_hours: int = Field(default=168, ge=1)
    min_local_coverage: int = Field(default=50, ge=1)
    relevance_tau: float = Field(default=0.35, ge=0.0, le=1.0)
    stop_page_min_relevant_ratio: float = Field(default=0.20, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1)
    export_dir: str = "data/exports"
    export_ttl_hours: int = Field(default=72, ge=1)

    # Shared HTTP & per-source official rate limits
    http_timeout_seconds: float = Field(default=30.0, gt=0.0)
    http_connect_timeout_seconds: float = Field(default=10.0, gt=0.0)
    http_max_retries: int = Field(default=4, ge=0)
    http_base_backoff_seconds: float = Field(default=1.0, ge=0.0)
    http_max_backoff_seconds: float = Field(default=30.0, gt=0.0)
    http_circuit_threshold: int = Field(default=5, ge=1)
    http_circuit_recovery_seconds: float = Field(default=60.0, gt=0.0)
    arxiv_max_rate: float = 1.0
    arxiv_time_period: float = 3.0
    arxiv_concurrency: int = 1
    openalex_max_rate: float = 10.0
    openalex_time_period: float = 1.0
    openalex_concurrency: int = 5
    crossref_max_rate: float = 10.0
    crossref_time_period: float = 1.0
    crossref_concurrency: int = 5
    s2_max_rate: float = 1.0
    s2_time_period: float = 1.0
    s2_concurrency: int = 1
    pubmed_max_rate: float = 3.0
    pubmed_api_key_max_rate: float = 10.0
    pubmed_time_period: float = 1.0
    pubmed_concurrency: int = 3


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached process-wide Settings instance."""
    return Settings()
