"""Gemini / LiteLLM client, cost guardrails (S3), SQL/cluster tools, and grounded RAG answering."""

from __future__ import annotations

from arxivlm.llm.answer import (
    AnswerResponse,
    answer_question,
    build_rag_context,
    extract_valid_citations,
)
from arxivlm.llm.budget import (
    check_budget,
    estimate_cost_usd,
    get_cost_summary,
    record_usage,
    validate_budget_limits,
)
from arxivlm.llm.client import LLMClient
from arxivlm.llm.tools import (
    build_topic_clusters_from_items,
    compute_dataset_stats,
    count_by_year,
    execute_stats_tool,
    get_papers,
    get_stats_tool_definitions,
    kmeans_numpy,
    search_within,
    source_distribution,
    top_authors,
    top_cited_papers,
    top_venues,
    topic_clusters,
)

__all__ = [
    "AnswerResponse",
    "LLMClient",
    "answer_question",
    "build_rag_context",
    "build_topic_clusters_from_items",
    "check_budget",
    "compute_dataset_stats",
    "count_by_year",
    "estimate_cost_usd",
    "execute_stats_tool",
    "extract_valid_citations",
    "get_cost_summary",
    "get_papers",
    "get_stats_tool_definitions",
    "kmeans_numpy",
    "record_usage",
    "search_within",
    "source_distribution",
    "top_authors",
    "top_cited_papers",
    "top_venues",
    "topic_clusters",
    "validate_budget_limits",
]
