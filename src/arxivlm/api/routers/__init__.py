"""FastAPI route modules for search, RAG Q&A, watches, and system/UI endpoints."""

from __future__ import annotations

from arxivlm.api.routers import ask, search, system, watches

__all__ = [
    "ask",
    "search",
    "system",
    "watches",
]
