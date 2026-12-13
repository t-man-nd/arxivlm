"""Core configuration, structured logging, exceptions, and boundary schemas."""

from __future__ import annotations

from arxivlm.core.config import Settings, get_settings
from arxivlm.core.errors import (
    ArxivLMError,
    BudgetExceededError,
    NotFoundError,
    RateLimitError,
    SourceError,
    ValidationFallbackError,
)

__all__ = [
    "ArxivLMError",
    "BudgetExceededError",
    "NotFoundError",
    "RateLimitError",
    "Settings",
    "SourceError",
    "ValidationFallbackError",
    "get_settings",
]
