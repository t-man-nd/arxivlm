"""Metadata normalization, multi-source deduplication, embedding, indexing, and watch pipeline components."""

from __future__ import annotations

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
from arxivlm.pipeline.watch import create_or_update_watch, list_watches, record_watch_delta

__all__ = [
    "DeterministicHashEmbedder",
    "Embedder",
    "FastEmbedder",
    "compute_content_hash",
    "compute_title_hash",
    "create_or_update_watch",
    "dedup_and_merge",
    "extract_first_author_surname",
    "format_paper_text",
    "list_watches",
    "normalize_doi",
    "normalize_title",
    "rebuild_inverted_index_abstract",
    "record_watch_delta",
    "strip_arxiv_version",
    "strip_jats_html",
    "upsert_papers",
]
