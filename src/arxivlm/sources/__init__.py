"""Scholarly API source adapters, protocol definitions, and default factory."""

from __future__ import annotations

from arxivlm.core.config import Settings, get_settings
from arxivlm.sources.arxiv import ArxivAdapter
from arxivlm.sources.base import SourceAdapter
from arxivlm.sources.crossref import CrossrefAdapter
from arxivlm.sources.http import ScholarlyHttpClient
from arxivlm.sources.openalex import OpenAlexAdapter
from arxivlm.sources.pubmed import PubMedAdapter
from arxivlm.sources.semantic_scholar import SemanticScholarAdapter


def build_default_adapters(
    http_client: ScholarlyHttpClient,
    settings: Settings | None = None,
) -> list[SourceAdapter]:
    """Instantiate all 5 official scholarly source adapters configured with polite-pool credentials."""
    cfg = settings if settings is not None else get_settings()
    return [
        ArxivAdapter(http_client),
        OpenAlexAdapter(http_client, mailto=cfg.contact_email, api_key=cfg.openalex_api_key),
        CrossrefAdapter(http_client, mailto=cfg.contact_email),
        SemanticScholarAdapter(http_client, api_key=cfg.s2_api_key),
        PubMedAdapter(http_client, api_key=cfg.ncbi_api_key),
    ]


__all__ = [
    "ArxivAdapter",
    "CrossrefAdapter",
    "OpenAlexAdapter",
    "PubMedAdapter",
    "ScholarlyHttpClient",
    "SemanticScholarAdapter",
    "SourceAdapter",
    "build_default_adapters",
]
