"""Domain exception hierarchy for arxivLM."""

from __future__ import annotations


class ArxivLMError(Exception):
    """Base exception for all arxivLM domain errors."""


class SourceError(ArxivLMError):
    """Raised when an upstream scholarly API request or payload parse fails."""

    def __init__(self, source: str, message: str = "Upstream source error") -> None:
        self.source = source
        self.message = message
        super().__init__(f"[{source}] {message}")


class RateLimitError(SourceError):
    """Raised when an upstream scholarly API enforces rate limiting (HTTP 429)."""

    def __init__(
        self,
        source: str,
        message: str = "Rate limit exceeded",
        retry_after: float | None = None,
    ) -> None:
        self.retry_after = retry_after
        detail = f"{message} (retry_after={retry_after}s)" if retry_after is not None else message
        super().__init__(source, detail)


class BudgetExceededError(ArxivLMError):
    """Raised when per-query or daily LLM token/USD guardrails (S3) are exceeded."""


class ValidationFallbackError(ArxivLMError):
    """Raised when LLM structured output fails validation and deterministic fallback triggers."""


class NotFoundError(ArxivLMError):
    """Raised when a requested query, dataset version, watch, or paper does not exist."""
