"""Metadata normalization, multi-source deduplication, and crawl/index pipeline components."""

from __future__ import annotations

from arxivlm.pipeline.dedup import dedup_and_merge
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

__all__ = [
    "compute_content_hash",
    "compute_title_hash",
    "dedup_and_merge",
    "extract_first_author_surname",
    "normalize_doi",
    "normalize_title",
    "rebuild_inverted_index_abstract",
    "strip_arxiv_version",
    "strip_jats_html",
]
