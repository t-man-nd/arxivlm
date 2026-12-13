"""Unit spec tests for S3 Gemini budget guardrails, LiteLLM client, and M4 query planner."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import litellm
import pytest

from arxivlm.core.config import Settings
from arxivlm.core.errors import BudgetExceededError, SourceError
from arxivlm.core.schemas import CostSummary, QueryFilters, QueryPlan
from arxivlm.db.models import LLMUsage, Query
from arxivlm.llm.budget import (
    check_budget,
    estimate_cost_usd,
    get_cost_summary,
    record_usage,
    validate_budget_limits,
)
from arxivlm.llm.client import LLMClient
from arxivlm.pipeline.planner import (
    build_fallback_plan,
    build_query_plan,
    compute_query_fingerprint,
    get_or_create_planned_query,
    plan_query,
)


class _FakeRow:
    """Lightweight SQLAlchemy Row double supporting tuple unpacking, indexing, and attribute access."""

    def __init__(self, values: tuple[Any, ...], names: tuple[str, ...]) -> None:
        self._values = values
        self._mapping = dict(zip(names, values, strict=False))

    def __getitem__(self, idx: int) -> Any:
        return self._values[idx]

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getattr__(self, name: str) -> Any:
        if name in self._mapping:
            return self._mapping[name]
        raise AttributeError(name)


class _FakeScalarResult:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def all(self) -> list[Any]:
        return list(self._items)

    def first(self) -> Any:
        return self._items[0] if self._items else None

    def one(self) -> Any:
        assert len(self._items) == 1
        return self._items[0]

    def one_or_none(self) -> Any:
        return self._items[0] if self._items else None

    def __iter__(self):
        return iter(self._items)


class _FakeExecuteResult:
    def __init__(self, rows: list[_FakeRow], entity_items: list[Any] | None = None) -> None:
        self._rows = rows
        self._entity_items = entity_items

    def all(self) -> list[_FakeRow]:
        return list(self._rows)

    def first(self) -> _FakeRow | None:
        return self._rows[0] if self._rows else None

    def one(self) -> _FakeRow:
        assert len(self._rows) == 1
        return self._rows[0]

    def one_or_none(self) -> _FakeRow | None:
        return self._rows[0] if self._rows else None

    def scalar(self) -> Any:
        if not self._rows:
            return None
        return self._rows[0][0]

    def scalar_one(self) -> Any:
        assert len(self._rows) == 1
        return self._rows[0][0]

    def scalar_one_or_none(self) -> Any:
        if not self._rows:
            return None
        return self._rows[0][0]

    def scalars(self) -> _FakeScalarResult:
        if self._entity_items is not None:
            return _FakeScalarResult(self._entity_items)
        return _FakeScalarResult([row[0] for row in self._rows])

    def mappings(self) -> list[dict[str, Any]]:
        return [dict(row._mapping) for row in self._rows]

    def __iter__(self):
        return iter(self._rows)


class FakeLLMUsageSession:
    """Offline AsyncSession double interpreting SQLAlchemy Select statements over in-memory LLMUsage rows."""

    def __init__(self, initial: list[LLMUsage] | None = None) -> None:
        self.records: list[LLMUsage] = list(initial or [])
        self._next_id = len(self.records) + 1
        self.flushed = False
        self.committed = False

    def add(self, obj: Any) -> None:
        if isinstance(obj, LLMUsage):
            if getattr(obj, "id", None) is None:
                obj.id = self._next_id
                self._next_id += 1
            if getattr(obj, "created_at", None) is None:
                obj.created_at = datetime.now(UTC)
            self.records.append(obj)

    async def flush(self) -> None:
        self.flushed = True

    async def commit(self) -> None:
        self.committed = True

    async def scalar(self, stmt: Any) -> Any:
        result = await self.execute(stmt)
        return result.scalar()

    async def scalars(self, stmt: Any) -> _FakeScalarResult:
        result = await self.execute(stmt)
        return result.scalars()

    async def execute(self, stmt: Any) -> _FakeExecuteResult:
        compiled = stmt.compile()
        sql = str(compiled).lower()
        params: dict[str, Any] = dict(compiled.params)
        where_sql = str(stmt.whereclause).lower() if getattr(stmt, "whereclause", None) is not None else ""

        cutoff_dt: datetime | None = None
        target_query_id: UUID | None = None
        has_query_id_param = False
        for key, val in params.items():
            key_l = key.lower()
            if isinstance(val, UUID) or "query_id" in key_l:
                target_query_id = val
                has_query_id_param = True
            elif isinstance(val, datetime):
                cutoff_dt = val if val.tzinfo is not None else val.replace(tzinfo=UTC)
            elif isinstance(val, date):
                cutoff_dt = datetime(val.year, val.month, val.day, tzinfo=UTC)

        filtered = list(self.records)
        if "query_id" in where_sql:
            if "is null" in where_sql:
                filtered = [r for r in filtered if r.query_id is None]
            elif has_query_id_param:
                filtered = [r for r in filtered if r.query_id == target_query_id]

        if "created_at" in where_sql:
            effective_cutoff = cutoff_dt or datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
            filtered = [
                r
                for r in filtered
                if (r.created_at if r.created_at.tzinfo else r.created_at.replace(tzinfo=UTC)) >= effective_cutoff
            ]

        cols = list(stmt.selected_columns)
        if len(cols) == len(LLMUsage.__table__.columns) and "sum(" not in sql and "count(" not in sql:
            rows = [_FakeRow((r,), ("llm_usage",)) for r in filtered]
            return _FakeExecuteResult(rows, entity_items=filtered)

        group_clauses = [str(g).lower() for g in getattr(stmt, "_group_by_clauses", ())]
        group_field: str | None = None
        if any("model" in g for g in group_clauses):
            group_field = "model"
        elif any("operation" in g for g in group_clauses):
            group_field = "operation"

        groups: list[tuple[str | None, list[LLMUsage]]] = []
        if group_field is not None:
            buckets: dict[str, list[LLMUsage]] = {}
            for rec in filtered:
                key = str(getattr(rec, group_field))
                buckets.setdefault(key, []).append(rec)
            groups = list(buckets.items())
        else:
            groups = [(None, filtered)]

        today_cutoff = cutoff_dt or datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        out_rows: list[_FakeRow] = []
        col_names = tuple(getattr(c, "name", f"col_{i}") for i, c in enumerate(cols))
        for group_key, items in groups:
            values: list[Any] = []
            for col in cols:
                expr = str(col).lower()
                has_coalesce = "coalesce(" in expr
                empty_num: int | float | None = 0 if (items or has_coalesce) else None
                if "model" in expr and "sum(" not in expr:
                    values.append(group_key)
                elif "operation" in expr and "sum(" not in expr:
                    values.append(group_key)
                elif "case" in expr and "created_at" in expr and "cost_usd" in expr:
                    today_items = [
                        r
                        for r in items
                        if (r.created_at if r.created_at.tzinfo else r.created_at.replace(tzinfo=UTC)) >= today_cutoff
                    ]
                    values.append(float(sum(r.cost_usd for r in today_items)) if (today_items or has_coalesce) else 0.0)
                elif "prompt_tokens" in expr and "completion_tokens" in expr:
                    total_tok = sum(r.prompt_tokens + r.completion_tokens for r in items)
                    values.append(int(total_tok) if items or has_coalesce else empty_num)
                elif "prompt_tokens" in expr:
                    values.append(int(sum(r.prompt_tokens for r in items)) if items or has_coalesce else empty_num)
                elif "completion_tokens" in expr:
                    values.append(int(sum(r.completion_tokens for r in items)) if items or has_coalesce else empty_num)
                elif "cached_tokens" in expr:
                    values.append(int(sum(r.cached_tokens for r in items)) if items or has_coalesce else empty_num)
                elif "cost_usd" in expr:
                    values.append(float(sum(r.cost_usd for r in items)) if items or has_coalesce else empty_num)
                elif "count(" in expr:
                    values.append(len(items))
                else:
                    values.append(empty_num)
            out_rows.append(_FakeRow(tuple(values), col_names))

        return _FakeExecuteResult(out_rows)


def _make_fake_llm_response(
    content: str,
    *,
    prompt_tokens: int = 120,
    completion_tokens: int = 80,
    cached_tokens: int = 30,
) -> Any:
    """Build a LiteLLM ModelResponse-compatible object for offline unit tests."""
    prompt_details = SimpleNamespace(cached_tokens=cached_tokens)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=prompt_details,
    )
    message = SimpleNamespace(content=content, role="assistant", tool_calls=None)
    choice = SimpleNamespace(index=0, message=message, finish_reason="stop")
    return SimpleNamespace(
        id="chatcmpl-test",
        model="gemini/gemini-2.5-flash",
        choices=[choice],
        usage=usage,
    )


# ---------------------------------------------------------------------------
# S3: arxivlm.llm.budget tests
# ---------------------------------------------------------------------------


def test_estimate_cost_usd_pricing_and_cache_discount() -> None:
    assert estimate_cost_usd("gemini/gemini-2.5-flash", 0, 0, cached_tokens=0) == 0.0

    flash_full = estimate_cost_usd("gemini/gemini-2.5-flash", 100_000, 10_000, cached_tokens=0)
    flash_cached = estimate_cost_usd("gemini/gemini-2.5-flash", 100_000, 10_000, cached_tokens=80_000)
    pro_full = estimate_cost_usd("gemini/gemini-2.5-pro", 100_000, 10_000, cached_tokens=0)

    assert flash_full > 0.0
    assert 0.0 <= flash_cached < flash_full
    assert pro_full > flash_full

    # Clamping cached_tokens > prompt_tokens never yields negative cost
    clamped = estimate_cost_usd("gemini/gemini-2.5-flash", 1_000, 0, cached_tokens=5_000)
    assert clamped >= 0.0

    # Unknown model still returns deterministic non-negative float without crashing
    unknown = estimate_cost_usd("custom/local-model", 10_000, 2_000, cached_tokens=1_000)
    assert unknown >= 0.0


def test_validate_budget_limits_enforces_all_three_caps() -> None:
    settings = Settings(
        llm_max_tokens_per_query=200_000,
        llm_max_cost_usd_per_query=0.50,
        llm_daily_budget_usd=5.00,
    )

    # Below all limits -> passes
    validate_budget_limits(settings, query_tokens_used=150_000, query_cost_usd=0.25, daily_cost_usd=2.50)

    # Per-query token cap reached/exceeded
    with pytest.raises(BudgetExceededError):
        validate_budget_limits(settings, query_tokens_used=200_000, query_cost_usd=0.10, daily_cost_usd=1.00)

    # Per-query USD cap reached/exceeded
    with pytest.raises(BudgetExceededError):
        validate_budget_limits(settings, query_tokens_used=10_000, query_cost_usd=0.50, daily_cost_usd=1.00)

    # Daily UTC USD cap reached/exceeded
    with pytest.raises(BudgetExceededError):
        validate_budget_limits(settings, query_tokens_used=10_000, query_cost_usd=0.10, daily_cost_usd=5.00)


async def test_record_usage_check_budget_and_cost_summary_offline() -> None:
    now = datetime.now(UTC)
    yesterday = now - timedelta(days=2)
    q1 = uuid4()
    q2 = uuid4()

    historical = LLMUsage(
        id=1,
        query_id=q2,
        operation="answer",
        model="gemini/gemini-2.5-pro",
        prompt_tokens=50_000,
        completion_tokens=10_000,
        cached_tokens=20_000,
        cost_usd=1.25,
        latency_ms=850,
        created_at=yesterday,
    )
    session = FakeLLMUsageSession(initial=[historical])
    settings = Settings(
        llm_max_tokens_per_query=10_000,
        llm_max_cost_usd_per_query=0.50,
        llm_daily_budget_usd=2.00,
    )

    # Fresh query q1 is well within budget (yesterday's 1.25 USD doesn't count toward today's daily spend)
    await check_budget(session, q1, settings=settings)  # type: ignore[arg-type]

    rec = await record_usage(
        session,  # type: ignore[arg-type]
        query_id=q1,
        operation="plan",
        model="gemini/gemini-2.5-flash",
        prompt_tokens=6_000,
        completion_tokens=4_500,
        cached_tokens=1_000,
        cost_usd=0.05,
        latency_ms=320,
    )
    assert isinstance(rec, LLMUsage)
    assert rec.query_id == q1
    assert rec.cached_tokens == 1_000
    assert rec.latency_ms == 320

    # q1 now has 10_500 tokens >= 10_000 limit -> BudgetExceededError
    with pytest.raises(BudgetExceededError):
        await check_budget(session, q1, settings=settings)  # type: ignore[arg-type]

    # Another query q2 today is still below daily cap (0.05 < 2.00)
    await check_budget(session, q2, settings=settings)  # type: ignore[arg-type]

    # Push today's spend over daily 2.00 USD cap
    await record_usage(
        session,  # type: ignore[arg-type]
        query_id=q2,
        operation="answer",
        model="gemini/gemini-2.5-pro",
        prompt_tokens=2_000,
        completion_tokens=1_000,
        cached_tokens=500,
        cost_usd=1.98,
        latency_ms=1100,
    )
    with pytest.raises(BudgetExceededError):
        await check_budget(session, uuid4(), settings=settings)  # type: ignore[arg-type]

    summary = await get_cost_summary(session, settings=settings)  # type: ignore[arg-type]
    assert isinstance(summary, CostSummary)
    assert summary.daily_budget_usd == pytest.approx(2.00)
    assert summary.daily_cost_usd == pytest.approx(2.03)
    assert summary.total_cost_usd == pytest.approx(3.28)
    assert summary.total_prompt_tokens == 58_000
    assert summary.total_completion_tokens == 15_500
    assert summary.total_cached_tokens == 21_500
    assert summary.by_model["gemini/gemini-2.5-flash"] == pytest.approx(0.05)
    assert summary.by_model["gemini/gemini-2.5-pro"] == pytest.approx(3.23)
    assert summary.by_operation["plan"] == pytest.approx(0.05)
    assert summary.by_operation["answer"] == pytest.approx(3.23)


# ---------------------------------------------------------------------------
# S3: arxivlm.llm.client tests (always mocked LiteLLM)
# ---------------------------------------------------------------------------


async def test_llm_client_checks_budget_before_calling_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    q_id = uuid4()
    exhausted_row = LLMUsage(
        id=1,
        query_id=q_id,
        operation="plan",
        model="gemini/gemini-2.5-flash",
        prompt_tokens=5_000,
        completion_tokens=1_000,
        cached_tokens=0,
        cost_usd=0.60,
        latency_ms=200,
        created_at=datetime.now(UTC),
    )
    session = FakeLLMUsageSession(initial=[exhausted_row])
    settings = Settings(gemini_api_key="test-key", llm_max_cost_usd_per_query=0.50)

    mock_acompletion = AsyncMock()
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    client = LLMClient(settings=settings)
    with pytest.raises(BudgetExceededError):
        await client.complete(
            session,  # type: ignore[arg-type]
            operation="plan",
            model=settings.llm_planner_model,
            messages=[{"role": "user", "content": "graph neural networks"}],
            query_id=q_id,
        )

    mock_acompletion.assert_not_awaited()


async def test_llm_client_retries_transient_error_and_records_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    session = FakeLLMUsageSession()
    settings = Settings(gemini_api_key="test-key")
    q_id = uuid4()

    fake_resp = _make_fake_llm_response(
        '{"ok": true}',
        prompt_tokens=1_000,
        completion_tokens=250,
        cached_tokens=400,
    )
    attempts = 0

    async def flaky_acompletion(**kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise litellm.ServiceUnavailableError(
                message="503 transient overload",
                llm_provider="gemini",
                model=kwargs.get("model", "gemini/gemini-2.5-flash"),
            )
        return fake_resp

    monkeypatch.setattr(litellm, "acompletion", flaky_acompletion)
    monkeypatch.setattr(litellm, "completion_cost", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("no map")))

    client = LLMClient(settings=settings)
    resp = await client.complete(
        session,  # type: ignore[arg-type]
        operation="plan",
        model=settings.llm_planner_model,
        messages=[{"role": "user", "content": "diffusion models"}],
        query_id=q_id,
    )

    assert resp is fake_resp
    assert attempts == 2
    assert len(session.records) == 1
    recorded = session.records[0]
    assert recorded.query_id == q_id
    assert recorded.operation == "plan"
    assert recorded.model == settings.llm_planner_model
    assert recorded.prompt_tokens == 1_000
    assert recorded.completion_tokens == 250
    assert recorded.cached_tokens == 400
    assert recorded.cost_usd > 0.0
    assert recorded.latency_ms >= 0


# ---------------------------------------------------------------------------
# M4: arxivlm.pipeline.planner tests
# ---------------------------------------------------------------------------


def test_compute_query_fingerprint_is_deterministic_and_filter_sensitive() -> None:
    fp1 = compute_query_fingerprint("  Graph   Neural Networks  ", None)
    fp2 = compute_query_fingerprint("graph neural networks", QueryFilters())
    fp_diff_year = compute_query_fingerprint("graph neural networks", QueryFilters(year_from=2022))
    fp_type_order_a = compute_query_fingerprint(
        "graph neural networks",
        QueryFilters(types=["preprint", "article"]),
    )
    fp_type_order_b = compute_query_fingerprint(
        "graph neural networks",
        QueryFilters(types=["article", "preprint"]),
    )

    assert isinstance(fp1, bytes)
    assert len(fp1) == 32
    assert fp1 == fp2
    assert fp1 != fp_diff_year
    assert fp_type_order_a == fp_type_order_b


def test_build_fallback_plan_translates_vietnamese_glossary_and_typos() -> None:
    filters = QueryFilters(year_from=2020, year_to=2025)
    plan = build_fallback_plan(
        "xu hướng nghỉên cứu học máy và mô hình ngôn ngữ lớn",
        filters=filters,
        max_papers=15_000,  # should clamp to D3 10_000
    )

    assert isinstance(plan, QueryPlan)
    assert plan.max_papers == 10_000
    assert plan.filters.year_from == 2020
    assert plan.filters.year_to == 2025

    sem_lower = plan.semantic_query.lower()
    assert "machine learning" in sem_lower
    assert "large language models" in sem_lower
    assert "research" in sem_lower
    assert "trends" in sem_lower or "survey" in sem_lower

    expected_sources = {"arxiv", "openalex", "crossref", "semantic_scholar", "pubmed"}
    assert expected_sources.issubset(plan.source_queries.keys())
    for src in expected_sources:
        q_str = plan.source_queries[src].lower()
        assert q_str.strip() != ""
        assert "machine learning" in q_str

    # Check additional required Vietnamese CS/AI glossary phrases
    rag_plan = build_fallback_plan("trí tuệ nhân tạo học sâu và truy xuất tăng cường sinh")
    rag_sem = rag_plan.semantic_query.lower()
    assert "artificial intelligence" in rag_sem
    assert "deep learning" in rag_sem
    assert "retrieval augmented generation" in rag_sem


async def test_build_query_plan_uses_llm_structured_output_and_prompt_file(repo_root: Path) -> None:
    prompt_path = repo_root / "src" / "arxivlm" / "llm" / "prompts" / "planner.md"
    assert prompt_path.is_file(), "Expected planner prompt file at src/arxivlm/llm/prompts/planner.md"

    llm_json = QueryPlan(
        intent="survey",
        language="vi",
        semantic_query="machine learning research trends and foundation models",
        source_queries={
            "arxiv": 'all:"machine learning" AND all:survey',
            "openalex": "machine learning survey",
            "crossref": "machine learning survey",
            "semantic_scholar": '"machine learning" survey',
            "pubmed": '"machine learning"[Title/Abstract]',
        },
        filters=QueryFilters(year_from=2021, year_to=2025),
        max_papers=8_000,
    ).model_dump_json()

    fake_client = AsyncMock(spec=LLMClient)
    fake_client.complete.return_value = _make_fake_llm_response(llm_json)
    settings = Settings(gemini_api_key="test-gemini-key")

    plan = await build_query_plan(
        "xu hướng học máy",
        filters=QueryFilters(year_from=2021, year_to=2025),
        max_papers=12_000,  # clamped <= 10_000
        llm_client=fake_client,
        session=None,
        query_id=uuid4(),
        settings=settings,
    )

    assert fake_client.complete.await_count == 1
    assert plan.intent == "survey"
    assert plan.max_papers <= 10_000
    assert "machine learning" in plan.semantic_query
    assert set(plan.source_queries) >= {"arxiv", "openalex", "crossref", "semantic_scholar", "pubmed"}


async def test_build_query_plan_fallbacks_missing_key_invalid_json_error_and_budget() -> None:
    # 1. Missing GEMINI_API_KEY for gemini/* model -> immediate fallback without calling LLM
    client_no_key = AsyncMock(spec=LLMClient)
    no_key_settings = Settings(gemini_api_key=None, llm_planner_model="gemini/gemini-2.5-flash")
    plan_no_key = await build_query_plan(
        "học sâu cho thị giác",
        llm_client=client_no_key,
        settings=no_key_settings,
    )
    client_no_key.complete.assert_not_awaited()
    assert "deep learning" in plan_no_key.semantic_query.lower()

    # 2. Invalid JSON returned by LLM -> deterministic fallback
    client_bad_json = AsyncMock(spec=LLMClient)
    client_bad_json.complete.return_value = _make_fake_llm_response("{not-valid-json!!")
    key_settings = Settings(gemini_api_key="test-key")
    plan_bad_json = await build_query_plan(
        "học máy",
        llm_client=client_bad_json,
        settings=key_settings,
    )
    assert "machine learning" in plan_bad_json.semantic_query.lower()

    # 3. Upstream SourceError / exception -> deterministic fallback
    client_err = AsyncMock(spec=LLMClient)
    client_err.complete.side_effect = SourceError("gemini", "upstream timeout")
    plan_err = await build_query_plan(
        "trí tuệ nhân tạo",
        llm_client=client_err,
        settings=key_settings,
    )
    assert "artificial intelligence" in plan_err.semantic_query.lower()

    # 4. BudgetExceededError with planner_fallback_on_budget=True -> fallback
    client_budget = AsyncMock(spec=LLMClient)
    client_budget.complete.side_effect = BudgetExceededError("daily budget exceeded")
    fallback_on_budget_settings = Settings(gemini_api_key="test-key", planner_fallback_on_budget=True)
    plan_budget_fb = await build_query_plan(
        "mô hình ngôn ngữ lớn",
        llm_client=client_budget,
        settings=fallback_on_budget_settings,
    )
    assert "large language models" in plan_budget_fb.semantic_query.lower()

    # 5. BudgetExceededError with planner_fallback_on_budget=False -> re-raises
    strict_budget_settings = Settings(gemini_api_key="test-key", planner_fallback_on_budget=False)
    with pytest.raises(BudgetExceededError):
        await build_query_plan(
            "mô hình ngôn ngữ lớn",
            llm_client=client_budget,
            settings=strict_budget_settings,
        )


# ---------------------------------------------------------------------------
# VERIFY edge-case tests (multilingual typo expansion, client retries, plan_query)
# ---------------------------------------------------------------------------

_VI_CHAR_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    flags=re.IGNORECASE,
)


def test_build_fallback_plan_exact_vietnamese_typo_query_across_all_5_sources() -> None:
    """Prove 'Xu hướng nghỉên cứu cho học máy hiện nay là gì?' expands cleanly across all 5 sources."""
    plan = build_fallback_plan("Xu hướng nghỉên cứu cho học máy hiện nay là gì?")

    assert plan.language == "vi"
    assert plan.intent == "survey"
    sem = plan.semantic_query.lower()
    assert "machine learning" in sem
    assert "research" in sem
    assert "trends" in sem
    assert "nghỉên" not in sem
    assert not _VI_CHAR_RE.search(plan.semantic_query)

    assert "machine learning" in plan.keywords.must
    assert {"research", "trends"}.issubset(set(plan.keywords.should))

    expected_sources = ("arxiv", "openalex", "crossref", "semantic_scholar", "pubmed")
    assert set(plan.source_queries.keys()) == set(expected_sources)
    for src in expected_sources:
        sq = plan.source_queries[src]
        sq_lower = sq.lower()
        assert "machine learning" in sq_lower, f"{src} missing 'machine learning': {sq}"
        assert "nghỉên" not in sq_lower, f"{src} leaked typo 'nghỉên': {sq}"
        assert not _VI_CHAR_RE.search(sq), f"{src} leaked Vietnamese diacritics: {sq}"
        assert any(tok in sq_lower for tok in ("trends", "survey", "review", "research")), (
            f"{src} missing survey/trends/research expansion: {sq}"
        )

    assert "research" in plan.source_queries["openalex"].lower()
    assert "trends" in plan.source_queries["openalex"].lower()
    assert "research" in plan.source_queries["crossref"].lower()
    assert "trends" in plan.source_queries["crossref"].lower()
    assert "trends" in plan.source_queries["arxiv"].lower()


def test_build_fallback_plan_unaccented_vi_english_and_empty_queries() -> None:
    # Unaccented Vietnamese detected via typo table
    unaccented = build_fallback_plan("xu huong hoc may")
    assert unaccented.language == "vi"
    assert unaccented.intent == "survey"
    assert "machine learning" in unaccented.semantic_query.lower()

    # Vietnamese + domain residual identifier (e.g. model/dataset acronym)
    mixed = build_fallback_plan("học máy với LoRA2026")
    assert mixed.language == "vi"
    assert "machine learning" in mixed.semantic_query.lower()
    assert "lora2026" in mixed.semantic_query.lower()

    # English multi-word survey query (>3 residual tokens) and short query (<=3 residual tokens)
    en_long = build_fallback_plan("Survey of graph neural networks for molecular property prediction")
    assert en_long.language == "en"
    assert en_long.intent == "survey"
    assert len(en_long.keywords.must) >= 1

    en_short = build_fallback_plan("quantum error correction")
    assert en_short.language == "en"
    assert en_short.keywords.must == ["quantum error correction"]

    # Empty / punctuation-only query degrades gracefully to "scientific research"
    empty_plan = build_fallback_plan("   ???   ")
    assert empty_plan.semantic_query == "scientific research"
    assert all(q.strip() != "" for q in empty_plan.source_queries.values())


async def test_build_query_plan_code_fences_backfills_missing_fields_and_empty_choices() -> None:
    settings = Settings(gemini_api_key="test-key")

    # 1. Markdown ```json fenced response with blank semantic_query and partial source_queries
    partial_json = (
        "```json\n"
        '{"intent":"comparison","language":"vi","semantic_query":"   ",'
        '"source_queries":{"arxiv":"all:\\"deep learning\\""},'
        '"filters":{"year_from":2018,"year_to":2020,"types":["article"]},'
        '"max_papers":99999}\n'
        "```"
    )
    fenced_client = AsyncMock(spec=LLMClient)
    fenced_client.complete.return_value = {"choices": [{"message": {"content": partial_json}}]}

    user_filters = QueryFilters(year_from=2022, year_to=2025, types=["preprint"])
    plan = await build_query_plan(
        "so sánh học sâu",
        filters=user_filters,
        max_papers=5_000,
        llm_client=fenced_client,
        settings=settings,
    )
    assert plan.max_papers == 5_000
    assert plan.filters.year_from == 2022
    assert plan.filters.year_to == 2025
    assert plan.filters.types == ["preprint"]
    assert "deep learning" in plan.semantic_query.lower()
    for src in ("arxiv", "openalex", "crossref", "semantic_scholar", "pubmed"):
        assert plan.source_queries[src].strip() != ""

    # 2. Empty choices / missing message / non-string content -> fallback
    for empty_payload in (
        {"choices": []},
        {"choices": [{"message": None}]},
        {"choices": [{"message": {"content": None}}]},
    ):
        empty_client = AsyncMock(spec=LLMClient)
        empty_client.complete.return_value = empty_payload
        fb = await build_query_plan("học tăng cường", llm_client=empty_client, settings=settings)
        assert "reinforcement learning" in fb.semantic_query.lower()


async def test_llm_client_dict_usage_status_code_retry_exhaustion_and_non_transient_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = FakeLLMUsageSession()
    settings = Settings(gemini_api_key="test-key")
    client = LLMClient(settings=settings, max_retries=2, base_backoff_seconds=0.0, max_backoff_seconds=0.0)
    assert client.settings is settings

    # 1. Dict response with cache_read_input_tokens and valid litellm.completion_cost
    dict_resp = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {
            "prompt_tokens": 200,
            "completion_tokens": 50,
            "cache_read_input_tokens": 120,
        },
    }
    captured_kwargs: dict[str, Any] = {}

    async def ok_acompletion(**kwargs: Any) -> Any:
        captured_kwargs.update(kwargs)
        return dict_resp

    monkeypatch.setattr(litellm, "acompletion", ok_acompletion)
    monkeypatch.setattr(litellm, "completion_cost", lambda **kwargs: 0.0042)

    out = await client.complete(
        session,  # type: ignore[arg-type]
        operation="answer",
        messages=[{"role": "user", "content": "hi"}],
        response_format={"type": "json_object"},
        temperature=0.2,
        max_tokens=512,
    )
    assert out == dict_resp
    assert captured_kwargs["response_format"] == {"type": "json_object"}
    assert captured_kwargs["temperature"] == 0.2
    assert captured_kwargs["max_tokens"] == 512
    assert session.records[-1].cached_tokens == 120
    assert session.records[-1].cost_usd == pytest.approx(0.0042)

    # 2. Response without usage field
    monkeypatch.setattr(litellm, "acompletion", AsyncMock(return_value={"choices": []}))
    monkeypatch.setattr(litellm, "completion_cost", lambda **kwargs: 0.0)
    await client.complete(
        session,  # type: ignore[arg-type]
        operation="plan",
        messages=[{"role": "user", "content": "empty usage"}],
    )
    assert session.records[-1].prompt_tokens == 0
    assert session.records[-1].cost_usd == 0.0

    # 3. Custom 429 status_code exception exhausts max_retries -> raises SourceError
    class _Custom429Error(Exception):
        status_code = 429

    calls_429 = 0

    async def always_429(**kwargs: Any) -> Any:
        nonlocal calls_429
        calls_429 += 1
        raise _Custom429Error("rate limit")

    monkeypatch.setattr(litellm, "acompletion", always_429)
    with pytest.raises(SourceError, match="LiteLLM request failed"):
        await client.complete(None, operation="plan", messages=[{"role": "user", "content": "q"}])
    assert calls_429 == 3  # initial + 2 retries

    # 4. Non-transient ValueError fails immediately without retry
    calls_val = 0

    async def bad_arg(**kwargs: Any) -> Any:
        nonlocal calls_val
        calls_val += 1
        raise ValueError("invalid schema")

    monkeypatch.setattr(litellm, "acompletion", bad_arg)
    with pytest.raises(SourceError):
        await client.complete(None, operation="plan", messages=[{"role": "user", "content": "q"}])
    assert calls_val == 1

    # 5. BudgetExceededError inside acompletion propagates directly
    monkeypatch.setattr(litellm, "acompletion", AsyncMock(side_effect=BudgetExceededError("cap hit")))
    with pytest.raises(BudgetExceededError):
        await client.complete(None, operation="plan", messages=[{"role": "user", "content": "q"}])


class _FakeQueryPlanSession:
    """In-memory AsyncSession double storing Query rows keyed by SHA-256 fingerprint."""

    def __init__(self, initial: list[Query] | None = None) -> None:
        self.queries: list[Query] = list(initial or [])
        self.flushes = 0

    def add(self, obj: Any) -> None:
        if isinstance(obj, Query) and obj not in self.queries:
            self.queries.append(obj)

    async def flush(self) -> None:
        self.flushes += 1

    async def execute(self, stmt: Any) -> _FakeExecuteResult:
        params = dict(stmt.compile().params)
        fp = next((v for v in params.values() if isinstance(v, bytes)), None)
        matched = [q for q in self.queries if q.fingerprint == fp]
        rows = [_FakeRow((q,), ("query",)) for q in matched]
        return _FakeExecuteResult(rows, entity_items=matched)


async def test_get_or_create_planned_query_fingerprint_dedup_and_invalid_cached_plan() -> None:
    assert plan_query is get_or_create_planned_query
    session = _FakeQueryPlanSession()
    no_key_settings = Settings(gemini_api_key=None)

    # 1. Fresh query -> creates Query row, computes plan, returns reused=False
    q_row1, plan1, reused1 = await get_or_create_planned_query(
        session,  # type: ignore[arg-type]
        "  Xu hướng nghỉên cứu cho học máy hiện nay là gì?  ",
        filters=QueryFilters(year_from=2021),
        settings=no_key_settings,
    )
    assert reused1 is False
    assert len(session.queries) == 1
    assert "machine learning" in plan1.semantic_query.lower()

    # 2. Equivalent normalized query + same filters -> reuses existing Query row (reused=True)
    llm_mock = AsyncMock(spec=LLMClient)
    q_row2, plan2, reused2 = await get_or_create_planned_query(
        session,  # type: ignore[arg-type]
        "xu hướng nghỉên cứu cho học máy hiện nay là gì?",
        filters=QueryFilters(year_from=2021),
        llm_client=llm_mock,
        settings=Settings(gemini_api_key="should-not-be-called-on-cache-hit"),
    )
    assert reused2 is True
    assert q_row2.id == q_row1.id
    assert plan2.semantic_query == plan1.semantic_query
    llm_mock.complete.assert_not_awaited()

    # 3. Corrupted cached plan dict on existing Query row -> re-plans in-place and returns reused=False
    q_row1.plan = {"max_papers": -999}  # invalid QueryPlan (max_papers < 1 and missing fields)
    q_row3, plan3, reused3 = await get_or_create_planned_query(
        session,  # type: ignore[arg-type]
        "xu hướng nghỉên cứu cho học máy hiện nay là gì?",
        filters=QueryFilters(year_from=2021),
        settings=no_key_settings,
    )
    assert reused3 is False
    assert q_row3.id == q_row1.id
    assert "machine learning" in plan3.semantic_query.lower()
