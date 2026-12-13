"""Async LiteLLM wrapper with pre-call S3 budget checks, transient retries, and usage metering."""

from __future__ import annotations

import asyncio
import time
from typing import Any
from uuid import UUID

import litellm
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.config import Settings, get_settings
from arxivlm.core.errors import BudgetExceededError, SourceError
from arxivlm.core.logging import get_logger
from arxivlm.llm.budget import check_budget, estimate_cost_usd, record_usage

logger = get_logger(__name__)

_TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _is_transient_llm_error(exc: BaseException) -> bool:
    transient_types: tuple[type[BaseException], ...] = tuple(
        cls
        for name in (
            "RateLimitError",
            "ServiceUnavailableError",
            "APIConnectionError",
            "Timeout",
            "InternalServerError",
        )
        if isinstance((cls := getattr(litellm, name, None)), type) and issubclass(cls, BaseException)
    )
    if transient_types and isinstance(exc, transient_types):
        return True
    status_code = getattr(exc, "status_code", None)
    return isinstance(status_code, int) and status_code in _TRANSIENT_STATUS_CODES


def _extract_usage_counts(response: Any) -> tuple[int, int, int]:
    """Extract ``(prompt_tokens, completion_tokens, cached_tokens)`` from a LiteLLM response."""
    usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0

    def _field(obj: Any, key: str) -> Any:
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    prompt_tokens = max(0, int(_field(usage, "prompt_tokens") or 0))
    completion_tokens = max(0, int(_field(usage, "completion_tokens") or 0))

    raw_cached = _field(usage, "cached_tokens")
    if raw_cached is None:
        details = _field(usage, "prompt_tokens_details")
        if details is not None:
            raw_cached = _field(details, "cached_tokens")
    if raw_cached is None:
        raw_cached = _field(usage, "cache_read_input_tokens")

    cached_tokens = max(0, min(int(raw_cached or 0), prompt_tokens))
    return prompt_tokens, completion_tokens, cached_tokens


def _compute_response_cost_usd(
    response: Any,
    *,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
) -> float:
    """Compute response cost via ``litellm.completion_cost`` with deterministic Gemini fallback pricing."""
    try:
        raw_cost = float(litellm.completion_cost(completion_response=response, model=model))
        if raw_cost > 0.0 or (prompt_tokens == 0 and completion_tokens == 0 and raw_cost == 0.0):
            return raw_cost
    except Exception:
        pass
    return estimate_cost_usd(
        model,
        prompt_tokens,
        completion_tokens,
        cached_tokens=cached_tokens,
    )


class LLMClient:
    """Budget-enforced async LiteLLM client supporting Gemini Flash/Pro structured outputs and retries."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        max_retries: int = 3,
        base_backoff_seconds: float = 0.1,
        max_backoff_seconds: float = 4.0,
    ) -> None:
        self._settings = settings if settings is not None else get_settings()
        self._max_retries = max(0, int(max_retries))
        self._base_backoff_seconds = max(0.0, float(base_backoff_seconds))
        self._max_backoff_seconds = max(self._base_backoff_seconds, float(max_backoff_seconds))

    @property
    def settings(self) -> Settings:
        """Return active configuration bound to this LLM client."""
        return self._settings

    async def complete(
        self,
        session: AsyncSession | None,
        *,
        operation: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        query_id: UUID | None = None,
        response_format: Any | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Check S3 budget caps, execute ``litellm.acompletion`` with transient retries, and meter usage."""
        target_model = model or self._settings.llm_planner_model

        if session is not None:
            await check_budget(session, query_id, settings=self._settings)

        call_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            **kwargs,
        }
        if response_format is not None:
            call_kwargs["response_format"] = response_format
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        if "api_key" not in call_kwargs and self._settings.gemini_api_key and target_model.lower().startswith("gemini"):
            call_kwargs["api_key"] = self._settings.gemini_api_key

        t0 = time.perf_counter()
        last_exc: BaseException | None = None
        response: Any = None

        for attempt in range(self._max_retries + 1):
            try:
                response = await litellm.acompletion(**call_kwargs)
                last_exc = None
                break
            except BudgetExceededError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries and _is_transient_llm_error(exc):
                    delay = min(self._max_backoff_seconds, self._base_backoff_seconds * (2**attempt))
                    logger.warning(
                        "llm_transient_retry",
                        query_id=str(query_id) if query_id else None,
                        operation=operation,
                        model=target_model,
                        attempt=attempt + 1,
                        delay_seconds=delay,
                        error=str(exc),
                    )
                    if delay > 0.0:
                        await asyncio.sleep(delay)
                    continue
                raise SourceError("llm", f"LiteLLM request failed for {target_model}: {exc}") from exc

        if last_exc is not None:
            raise SourceError("llm", f"LiteLLM request exhausted retries for {target_model}: {last_exc}")

        latency_ms = max(0, int(round((time.perf_counter() - t0) * 1000)))
        prompt_tokens, completion_tokens, cached_tokens = _extract_usage_counts(response)
        cost_usd = _compute_response_cost_usd(
            response,
            model=target_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )

        if session is not None:
            await record_usage(
                session,
                query_id=query_id,
                operation=operation,
                model=target_model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
            )

        return response
