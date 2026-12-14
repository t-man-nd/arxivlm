"""FastAPI HTTP API, SSE streaming, and Jinja2 + HTMX Web UI package."""

from __future__ import annotations

from arxivlm.api.main import app, create_app

__all__ = [
    "app",
    "create_app",
]
