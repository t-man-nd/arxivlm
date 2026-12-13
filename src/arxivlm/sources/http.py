"""Shared async HTTP client with per-source rate limits, retries, and circuit breakers."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Any, Self

import httpx
from aiolimiter import AsyncLimiter
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception_type, stop_after_attempt
from tenacity.wait import wait_base

from arxivlm.core.config import Settings, get_settings
from arxivlm.core.errors import RateLimitError, SourceError
from arxivlm.core.logging import get_logger

logger = get_logger(__name__)

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
QueryParamValue = str | int | float | bool | None
QueryParams = Mapping[str, QueryParamValue | Sequence[QueryParamValue]] | Sequence[tuple[str, QueryParamValue]]


def parse_retry_after(value: str | None) -> float | None:
    """Parse an HTTP Retry-After header (delta-seconds or HTTP-date) into non-negative seconds."""
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        target_dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if target_dt.tzinfo is None:
        target_dt = target_dt.replace(tzinfo=UTC)
    delta = (target_dt - datetime.now(tz=UTC)).total_seconds()
    return max(0.0, delta)


@dataclass
class _CircuitBreaker:
    """Simple per-source consecutive-failure circuit breaker."""

    source: str
    threshold: int
    recovery_timeout: float
    consecutive_failures: int = 0
    opened_at: float | None = None

    def check_allow(self) -> None:
        """Raise SourceError immediately if the circuit is currently open."""
        if self.opened_at is None:
            return
        elapsed = time.monotonic() - self.opened_at
        if elapsed >= self.recovery_timeout:
            # Transition to half-open: permit probe attempt
            return
        remaining = round(self.recovery_timeout - elapsed, 2)
        raise SourceError(
            self.source,
            f"Circuit breaker open after {self.consecutive_failures} consecutive failures (retry in {remaining}s)",
        )

    def record_success(self) -> None:
        """Reset consecutive failure count and close circuit."""
        self.consecutive_failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        """Increment failure count and trip circuit when reaching threshold."""
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.threshold:
            self.opened_at = time.monotonic()


class _RetryableUpstreamError(Exception):
    """Internal marker raised inside tenacity retry loop for retryable HTTP/transport errors."""

    def __init__(
        self,
        *,
        source: str,
        message: str,
        is_rate_limit: bool = False,
        retry_after: float | None = None,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.source = source
        self.message = message
        self.is_rate_limit = is_rate_limit
        self.retry_after = retry_after
        self.cause = cause


class _RetryAfterOrExponentialWait(wait_base):
    """Tenacity wait strategy honoring Retry-After header or jittered exponential backoff."""

    def __init__(self, base_backoff: float, max_backoff: float) -> None:
        self._base_backoff = base_backoff
        self._max_backoff = max_backoff

    def __call__(self, retry_state: RetryCallState) -> float:
        if retry_state.outcome is not None and retry_state.outcome.failed:
            exc = retry_state.outcome.exception()
            if isinstance(exc, _RetryableUpstreamError) and exc.retry_after is not None:
                return max(0.0, exc.retry_after)
        if self._base_backoff <= 0.0:
            return 0.0
        exp_delay = min(
            self._max_backoff,
            self._base_backoff * (2 ** max(0, retry_state.attempt_number - 1)),
        )
        jitter: float = random.uniform(0.8, 1.2)
        return float(min(self._max_backoff, exp_delay * jitter))


class ScholarlyHttpClient:
    """Shared async HTTP/2 client enforcing official rate limits, retries, and circuit breaking."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        max_retries: int | None = None,
        base_backoff: float | None = None,
        max_backoff: float | None = None,
        circuit_threshold: int | None = None,
        recovery_timeout: float | None = None,
        timeout: float | httpx.Timeout | None = None,
        limiters: Mapping[str, AsyncLimiter] | None = None,
        semaphores: Mapping[str, asyncio.Semaphore] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        cfg = settings if settings is not None else get_settings()
        self._settings = cfg
        self._max_retries = cfg.http_max_retries if max_retries is None else max_retries
        self._base_backoff = cfg.http_base_backoff_seconds if base_backoff is None else base_backoff
        self._max_backoff = cfg.http_max_backoff_seconds if max_backoff is None else max_backoff
        self._circuit_threshold = cfg.http_circuit_threshold if circuit_threshold is None else circuit_threshold
        self._recovery_timeout = cfg.http_circuit_recovery_seconds if recovery_timeout is None else recovery_timeout

        if timeout is None:
            self._timeout = httpx.Timeout(
                cfg.http_timeout_seconds,
                connect=min(cfg.http_connect_timeout_seconds, cfg.http_timeout_seconds),
            )
        elif isinstance(timeout, httpx.Timeout):
            self._timeout = timeout
        else:
            self._timeout = httpx.Timeout(timeout)

        self._user_agent = f"arxivLM/0.1.0 (mailto:{cfg.contact_email})"

        pubmed_rate = max(cfg.pubmed_max_rate, cfg.pubmed_api_key_max_rate) if cfg.ncbi_api_key else cfg.pubmed_max_rate
        default_limiters: dict[str, AsyncLimiter] = {
            "arxiv": AsyncLimiter(cfg.arxiv_max_rate, cfg.arxiv_time_period),
            "openalex": AsyncLimiter(cfg.openalex_max_rate, cfg.openalex_time_period),
            "crossref": AsyncLimiter(cfg.crossref_max_rate, cfg.crossref_time_period),
            "semantic_scholar": AsyncLimiter(cfg.s2_max_rate, cfg.s2_time_period),
            "pubmed": AsyncLimiter(pubmed_rate, cfg.pubmed_time_period),
        }
        if limiters:
            default_limiters.update(limiters)
        self._limiters = default_limiters

        default_semaphores: dict[str, asyncio.Semaphore] = {
            "arxiv": asyncio.Semaphore(max(1, cfg.arxiv_concurrency)),
            "openalex": asyncio.Semaphore(max(1, cfg.openalex_concurrency)),
            "crossref": asyncio.Semaphore(max(1, cfg.crossref_concurrency)),
            "semantic_scholar": asyncio.Semaphore(max(1, cfg.s2_concurrency)),
            "pubmed": asyncio.Semaphore(max(1, cfg.pubmed_concurrency)),
        }
        if semaphores:
            default_semaphores.update(semaphores)
        self._semaphores = default_semaphores

        self._circuits: dict[str, _CircuitBreaker] = {}
        self._external_client = client is not None
        self._client: httpx.AsyncClient | None = client

    @property
    def user_agent(self) -> str:
        """Return polite User-Agent string configured for upstream scholarly APIs."""
        return self._user_agent

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                http2=True,
                timeout=self._timeout,
                follow_redirects=True,
                headers={"User-Agent": self._user_agent},
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return self._client

    def _get_circuit(self, source: str) -> _CircuitBreaker:
        circuit = self._circuits.get(source)
        if circuit is None:
            circuit = _CircuitBreaker(
                source=source,
                threshold=self._circuit_threshold,
                recovery_timeout=self._recovery_timeout,
            )
            self._circuits[source] = circuit
        return circuit

    def _get_limiter(self, source: str) -> AsyncLimiter:
        limiter = self._limiters.get(source)
        if limiter is None:
            limiter = AsyncLimiter(5.0, 1.0)
            self._limiters[source] = limiter
        return limiter

    async def __aenter__(self) -> Self:
        self._ensure_client()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the owned underlying httpx.AsyncClient."""
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    async def _send_once(
        self,
        method: str,
        *,
        source: str,
        url: str,
        params: QueryParams | None = None,
        headers: Mapping[str, str] | None = None,
        data: Any = None,
        json: Any = None,
        request_timeout: float | httpx.Timeout | None = None,
    ) -> httpx.Response:
        client = self._ensure_client()
        limiter = self._get_limiter(source)
        semaphore = self._semaphores.get(source)

        merged_headers: dict[str, str] = {"User-Agent": self._user_agent}
        if headers:
            merged_headers.update(headers)

        req_kwargs: dict[str, Any] = {
            "params": params,
            "headers": merged_headers,
        }
        if data is not None:
            req_kwargs["data"] = data
        if json is not None:
            req_kwargs["json"] = json
        if request_timeout is not None:
            req_kwargs["timeout"] = request_timeout

        start = time.perf_counter()
        try:
            if semaphore is not None:
                async with semaphore, limiter:
                    response = await client.request(method, url, **req_kwargs)
            else:
                async with limiter:
                    response = await client.request(method, url, **req_kwargs)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
            logger.warning(
                "http_transport_error",
                source=source,
                method=method,
                url=url,
                latency_ms=latency_ms,
                error=str(exc),
            )
            raise _RetryableUpstreamError(
                source=source,
                message=f"Network error requesting {url}: {exc}",
                cause=exc,
            ) from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
        status = response.status_code

        if status == 429:
            retry_after = parse_retry_after(response.headers.get("Retry-After"))
            logger.warning(
                "http_rate_limited",
                source=source,
                method=method,
                url=url,
                status=status,
                retry_after=retry_after,
                latency_ms=latency_ms,
            )
            raise _RetryableUpstreamError(
                source=source,
                message=f"HTTP 429 rate limited by {url}",
                is_rate_limit=True,
                retry_after=retry_after,
            )

        if status in RETRYABLE_STATUS_CODES or status >= 500:
            retry_after = parse_retry_after(response.headers.get("Retry-After"))
            logger.warning(
                "http_upstream_5xx",
                source=source,
                method=method,
                url=url,
                status=status,
                retry_after=retry_after,
                latency_ms=latency_ms,
            )
            raise _RetryableUpstreamError(
                source=source,
                message=f"HTTP {status} upstream failure from {url}",
                retry_after=retry_after,
            )

        if status >= 400:
            logger.error(
                "http_client_error",
                source=source,
                method=method,
                url=url,
                status=status,
                latency_ms=latency_ms,
            )
            raise SourceError(source, f"HTTP {status} error from {url}")

        logger.debug(
            "http_request_ok",
            source=source,
            method=method,
            url=url,
            status=status,
            latency_ms=latency_ms,
        )
        return response

    async def request(
        self,
        method: str,
        *,
        source: str,
        url: str,
        params: QueryParams | None = None,
        headers: Mapping[str, str] | None = None,
        data: Any = None,
        json: Any = None,
        request_timeout: float | httpx.Timeout | None = None,
    ) -> httpx.Response:
        """Send an HTTP request for ``source`` with rate limiting, retries, and circuit breaker."""
        circuit = self._get_circuit(source)
        circuit.check_allow()

        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._max_retries + 1),
            wait=_RetryAfterOrExponentialWait(self._base_backoff, self._max_backoff),
            retry=retry_if_exception_type(_RetryableUpstreamError),
            reraise=True,
        )

        try:
            async for attempt in retrying:
                with attempt:
                    response = await self._send_once(
                        method,
                        source=source,
                        url=url,
                        params=params,
                        headers=headers,
                        data=data,
                        json=json,
                        request_timeout=request_timeout,
                    )
        except _RetryableUpstreamError as exc:
            circuit.record_failure()
            if exc.is_rate_limit:
                raise RateLimitError(
                    source,
                    exc.message,
                    retry_after=exc.retry_after,
                ) from exc
            if exc.cause is not None:
                raise SourceError(source, exc.message) from exc.cause
            raise SourceError(source, exc.message) from exc

        circuit.record_success()
        return response

    async def get(
        self,
        source: str,
        url: str,
        params: QueryParams | None = None,
        headers: Mapping[str, str] | None = None,
        *,
        request_timeout: float | httpx.Timeout | None = None,
    ) -> httpx.Response:
        """Perform a rate-limited, retrying HTTP GET request for ``source``."""
        return await self.request(
            "GET",
            source=source,
            url=url,
            params=params,
            headers=headers,
            request_timeout=request_timeout,
        )

    async def post(
        self,
        source: str,
        url: str,
        params: QueryParams | None = None,
        headers: Mapping[str, str] | None = None,
        *,
        data: Any = None,
        json: Any = None,
        request_timeout: float | httpx.Timeout | None = None,
    ) -> httpx.Response:
        """Perform a rate-limited, retrying HTTP POST request for ``source``."""
        return await self.request(
            "POST",
            source=source,
            url=url,
            params=params,
            headers=headers,
            data=data,
            json=json,
            request_timeout=request_timeout,
        )
