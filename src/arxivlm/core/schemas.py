"""Pydantic v2 boundary schemas for sources, query plans, search results, watches, and LLM costs."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class AuthorIn(BaseModel):
    """Normalized author record produced by a source adapter."""

    name: str
    orcid: str | None = None


class RawPaper(BaseModel):
    """Unnormalized single-paper payload returned by a source adapter page."""

    source: str
    external_id: str
    payload: dict[str, Any]


class PaperIn(BaseModel):
    """Normalized paper metadata ready for deduplication and indexing."""

    title: str
    abstract: str | None = None
    first_published: date | None = None
    date_source: str | None = None
    authors: list[AuthorIn] = Field(default_factory=list)
    doi: str | None = None
    arxiv_id: str | None = None
    pmid: str | None = None
    openalex_id: str | None = None
    s2_id: str | None = None
    venue: str | None = None
    citation_count: int | None = None
    source: str = "unknown"


class PaperOut(BaseModel):
    """Deduplicated paper representation returned by API endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    abstract: str | None = None
    first_published: date | None = None
    date_source: str | None = None
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None
    arxiv_id: str | None = None
    pmid: str | None = None
    openalex_id: str | None = None
    s2_id: str | None = None
    venue: str | None = None
    citation_count: int | None = None
    sources: list[str] = Field(default_factory=list)
    rank: int | None = None
    rrf_score: float | None = None
    cosine: float | None = None
    rerank_score: float | None = None


class Page[T](BaseModel):
    """Cursor-paginated page container."""

    items: list[T] = Field(default_factory=list)
    next_cursor: str | None = None
    total_estimated: int | None = None


class QueryFilters(BaseModel):
    """Date and document-type filters for a user query."""

    year_from: int | None = None
    year_to: int | None = None
    types: list[str] = Field(default_factory=lambda: ["article", "preprint"])


class KeywordsPlan(BaseModel):
    """Boolean keyword expansion produced by the query planner."""

    must: list[str] = Field(default_factory=list)
    should: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)


class QueryPlan(BaseModel):
    """Structured query execution plan (D1, D3)."""

    intent: str
    language: str = "en"
    semantic_query: str
    keywords: KeywordsPlan = Field(default_factory=KeywordsPlan)
    source_queries: dict[str, str] = Field(default_factory=dict)
    filters: QueryFilters = Field(default_factory=QueryFilters)
    max_papers: int = Field(default=10000, ge=1, le=10000)


class SearchStatus(BaseModel):
    """Progress and completion status for a search query."""

    query_id: UUID
    state: Literal["planning", "crawling", "indexing", "ready", "failed"] = "planning"
    partial: bool = False
    paper_count: int = 0
    per_source_fetched: dict[str, int] = Field(default_factory=dict)
    failed_sources: list[str] = Field(default_factory=list)
    latest_version: int | None = None


class DatasetVersionOut(BaseModel):
    """Immutable dataset version snapshot metadata (S2)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    query_id: UUID
    version_num: int
    paper_count: int
    sha256_manifest: str
    created_at: datetime


class WatchOut(BaseModel):
    """Saved scheduled watch status for incremental crawls (S2)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    query_id: UUID
    interval_hours: int
    enabled: bool = True
    last_run_at: datetime | None = None
    next_run_at: datetime | None = None
    latest_new_papers_count: int = 0


class CostSummary(BaseModel):
    """Aggregated Gemini token and USD usage summary (S3)."""

    daily_cost_usd: float = 0.0
    daily_budget_usd: float = 5.0
    total_cost_usd: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    by_model: dict[str, float] = Field(default_factory=dict)
    by_operation: dict[str, float] = Field(default_factory=dict)
