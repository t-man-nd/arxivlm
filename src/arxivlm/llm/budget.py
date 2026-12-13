"""Gemini / LiteLLM token and USD budget guardrails and usage metering (S3)."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.config import Settings, get_settings
from arxivlm.core.errors import BudgetExceededError
from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import CostSummary
from arxivlm.db.models import LLMUsage

logger = get_logger(__name__)

# Fallback USD pricing per 1,000,000 tokens: (uncached_input, cached_input, output)
_PRICING_PER_1M_USD: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("gemini-2.5-pro", (1.25, 0.3125, 10.00)),
    ("gemini-1.5-pro", (1.25, 0.3125, 5.00)),
    ("pro", (1.25, 0.3125, 10.00)),
    ("gemini-2.5-flash", (0.30, 0.075, 2.50)),
    ("gemini-2.0-flash", (0.15, 0.0375, 0.60)),
    ("gemini-1.5-flash", (0.15, 0.0375, 0.60)),
    ("flash", (0.30, 0.075, 2.50)),
)
_DEFAULT_PRICING_PER_1M_USD: tuple[float, float, float] = (0.50, 0.125, 1.50)


def _resolve_model_rates(model: str) -> tuple[float, float, float]:
    model_lower = model.lower()
    for needle, rates in _PRICING_PER_1M_USD:
        if needle in model_lower:
            return rates
    return _DEFAULT_PRICING_PER_1M_USD


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    cached_tokens: int = 0,
) -> float:
    """Estimate call cost in USD using fallback per-1M-token rates with cached-prompt discount."""
    safe_prompt = max(0, int(prompt_tokens))
    safe_completion = max(0, int(completion_tokens))
    if safe_prompt == 0 and safe_completion == 0:
        return 0.0

    safe_cached = max(0, min(int(cached_tokens), safe_prompt))
    uncached_prompt = safe_prompt - safe_cached

    in_rate, cached_rate, out_rate = _resolve_model_rates(model)
    cost = (
        (uncached_prompt / 1_000_000.0) * in_rate
        + (safe_cached / 1_000_000.0) * cached_rate
        + (safe_completion / 1_000_000.0) * out_rate
    )
    return max(0.0, float(cost))


def validate_budget_limits(
    settings: Settings,
    *,
    query_tokens_used: int = 0,
    query_cost_usd: float = 0.0,
    daily_cost_usd: float = 0.0,
) -> None:
    """Validate per-query token/USD caps and UTC daily USD cap, raising BudgetExceededError if reached."""
    if daily_cost_usd >= settings.llm_daily_budget_usd:
        raise BudgetExceededError(
            f"Daily LLM budget exceeded: ${daily_cost_usd:.4f} >= ${settings.llm_daily_budget_usd:.2f} UTC daily cap"
        )
    if query_tokens_used >= settings.llm_max_tokens_per_query:
        raise BudgetExceededError(
            f"Per-query token limit exceeded: {query_tokens_used} >= {settings.llm_max_tokens_per_query} tokens"
        )
    if query_cost_usd >= settings.llm_max_cost_usd_per_query:
        raise BudgetExceededError(
            f"Per-query cost limit exceeded: ${query_cost_usd:.4f} >= ${settings.llm_max_cost_usd_per_query:.2f}"
        )


async def check_budget(
    session: AsyncSession,
    query_id: UUID | None = None,
    *,
    settings: Settings | None = None,
) -> None:
    """Query ``llm_usage`` for UTC daily spend and per-query spend, enforcing S3 budget caps."""
    cfg = settings if settings is not None else get_settings()
    utc_today_start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)

    daily_stmt = select(func.coalesce(func.sum(LLMUsage.cost_usd), 0.0)).where(LLMUsage.created_at >= utc_today_start)
    daily_cost_usd = float((await session.execute(daily_stmt)).scalar() or 0.0)

    query_tokens_used = 0
    query_cost_usd = 0.0
    if query_id is not None:
        query_stmt = select(
            func.coalesce(func.sum(LLMUsage.prompt_tokens + LLMUsage.completion_tokens), 0),
            func.coalesce(func.sum(LLMUsage.cost_usd), 0.0),
        ).where(
            LLMUsage.query_id == query_id,
            LLMUsage.created_at >= utc_today_start,
        )
        q_row = (await session.execute(query_stmt)).one()
        query_tokens_used = int(q_row[0] or 0)
        query_cost_usd = float(q_row[1] or 0.0)

    validate_budget_limits(
        cfg,
        query_tokens_used=query_tokens_used,
        query_cost_usd=query_cost_usd,
        daily_cost_usd=daily_cost_usd,
    )


async def record_usage(
    session: AsyncSession,
    *,
    query_id: UUID | None,
    operation: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
    cost_usd: float | None = None,
    latency_ms: int = 0,
) -> LLMUsage:
    """Persist a metered LLM invocation record into ``llm_usage``."""
    safe_prompt = max(0, int(prompt_tokens))
    safe_completion = max(0, int(completion_tokens))
    safe_cached = max(0, min(int(cached_tokens), safe_prompt))
    resolved_cost = (
        max(0.0, float(cost_usd))
        if cost_usd is not None
        else estimate_cost_usd(model, safe_prompt, safe_completion, cached_tokens=safe_cached)
    )
    safe_latency = max(0, int(latency_ms))

    usage = LLMUsage(
        query_id=query_id,
        operation=operation,
        model=model,
        prompt_tokens=safe_prompt,
        completion_tokens=safe_completion,
        cached_tokens=safe_cached,
        cost_usd=resolved_cost,
        latency_ms=safe_latency,
    )
    session.add(usage)
    await session.flush()

    logger.info(
        "llm_usage_recorded",
        query_id=str(query_id) if query_id else None,
        operation=operation,
        model=model,
        prompt_tokens=safe_prompt,
        completion_tokens=safe_completion,
        cached_tokens=safe_cached,
        cost_usd=round(resolved_cost, 6),
        latency_ms=safe_latency,
    )
    return usage


async def get_cost_summary(
    session: AsyncSession,
    *,
    settings: Settings | None = None,
) -> CostSummary:
    """Aggregate today's UTC spend, cumulative tokens/spend, and breakdowns by model and operation."""
    cfg = settings if settings is not None else get_settings()
    utc_today_start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)

    daily_stmt = select(func.coalesce(func.sum(LLMUsage.cost_usd), 0.0)).where(LLMUsage.created_at >= utc_today_start)
    daily_cost_usd = float((await session.execute(daily_stmt)).scalar() or 0.0)

    totals_stmt = select(
        func.coalesce(func.sum(LLMUsage.cost_usd), 0.0),
        func.coalesce(func.sum(LLMUsage.prompt_tokens), 0),
        func.coalesce(func.sum(LLMUsage.completion_tokens), 0),
        func.coalesce(func.sum(LLMUsage.cached_tokens), 0),
    )
    totals_row = (await session.execute(totals_stmt)).one()

    by_model_stmt = select(
        LLMUsage.model,
        func.coalesce(func.sum(LLMUsage.cost_usd), 0.0),
    ).group_by(LLMUsage.model)
    by_model_rows = (await session.execute(by_model_stmt)).all()
    by_model = {str(row[0]): float(row[1] or 0.0) for row in by_model_rows if row[0] is not None}

    by_op_stmt = select(
        LLMUsage.operation,
        func.coalesce(func.sum(LLMUsage.cost_usd), 0.0),
    ).group_by(LLMUsage.operation)
    by_op_rows = (await session.execute(by_op_stmt)).all()
    by_operation = {str(row[0]): float(row[1] or 0.0) for row in by_op_rows if row[0] is not None}

    return CostSummary(
        daily_cost_usd=daily_cost_usd,
        daily_budget_usd=cfg.llm_daily_budget_usd,
        total_cost_usd=float(totals_row[0] or 0.0),
        total_prompt_tokens=int(totals_row[1] or 0),
        total_completion_tokens=int(totals_row[2] or 0),
        total_cached_tokens=int(totals_row[3] or 0),
        by_model=by_model,
        by_operation=by_operation,
    )
