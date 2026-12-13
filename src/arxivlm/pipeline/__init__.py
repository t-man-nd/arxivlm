"""Query planning, fan-out crawling, metadata normalization, deduplication, embedding, indexing, and watch pipeline."""

from __future__ import annotations

from arxivlm.pipeline.crawler import (
    CoverageCheckResult,
    CrawlSummary,
    allocate_source_budgets,
    check_local_coverage,
    crawl_query,
    execute_search_pipeline,
    run_fanout_crawl,
    should_stop_paging,
)
from arxivlm.pipeline.dedup import dedup_and_merge
from arxivlm.pipeline.embed import (
    DeterministicHashEmbedder,
    Embedder,
    FastEmbedder,
    format_paper_text,
)
from arxivlm.pipeline.index import upsert_papers
from arxivlm.pipeline.normalize import (
    compute_content_hash,
    compute_title_hash,
    extract_first_author_surname,
    normalize_doi,
    normalize_title,
    rebuild_inverted_index_abstract,
    strip_arxiv_version,
    strip_jats_html,
)
from arxivlm.pipeline.planner import (
    build_fallback_plan,
    build_query_plan,
    compute_query_fingerprint,
    get_or_create_planned_query,
    plan_query,
)
from arxivlm.pipeline.watch import create_or_update_watch, list_watches, record_watch_delta

__all__ = [
    "CoverageCheckResult",
    "CrawlSummary",
    "DeterministicHashEmbedder",
    "Embedder",
    "FastEmbedder",
    "allocate_source_budgets",
    "build_fallback_plan",
    "build_query_plan",
    "check_local_coverage",
    "compute_content_hash",
    "compute_query_fingerprint",
    "compute_title_hash",
    "crawl_query",
    "create_or_update_watch",
    "dedup_and_merge",
    "execute_search_pipeline",
    "extract_first_author_surname",
    "format_paper_text",
    "get_or_create_planned_query",
    "list_watches",
    "normalize_doi",
    "normalize_title",
    "plan_query",
    "rebuild_inverted_index_abstract",
    "record_watch_delta",
    "run_fanout_crawl",
    "should_stop_paging",
    "strip_arxiv_version",
    "strip_jats_html",
    "upsert_papers",
]
