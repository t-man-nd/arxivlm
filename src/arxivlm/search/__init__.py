"""Two-mode hybrid FTS + pgvector retrieval, RRF fusion, and optional cross-encoder reranking."""

from __future__ import annotations

from arxivlm.search.hybrid import discover_local_candidates, rank_query_dataset
from arxivlm.search.rerank import (
    FastEmbedReranker,
    PassthroughReranker,
    Reranker,
    build_reranker,
)

__all__ = [
    "FastEmbedReranker",
    "PassthroughReranker",
    "Reranker",
    "build_reranker",
    "discover_local_candidates",
    "rank_query_dataset",
]
