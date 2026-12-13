"""Unit spec tests for M3 dynamic 10k-cap streaming fan-out crawler and background worker."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

import arxivlm.pipeline.crawler as crawler_mod
from arxivlm.core.config import Settings
from arxivlm.core.errors import NotFoundError, SourceError
from arxivlm.core.schemas import AuthorIn, Page, PaperIn, QueryPlan, RawPaper
from arxivlm.db.models import CrawlJob, DatasetVersion, Query, WatchRun
from arxivlm.pipeline.crawler import (
    CoverageCheckResult,
    CrawlSummary,
    allocate_source_budgets,
    check_local_coverage,
    crawl_query,
    execute_search_pipeline,
    run_fanout_crawl,
    should_stop_paging,
)
from arxivlm.pipeline.embed import DeterministicHashEmbedder
from arxivlm.sources.base import SourceAdapter
from arxivlm.worker import tasks as worker_tasks
from arxivlm.worker.tasks import (
    BackgroundTaskRunner,
    process_pending_crawl_jobs,
    run_due_watches,
    run_worker_loop,
)


class FakeSourceAdapter:
    """In-memory SourceAdapter test double with scripted pages and optional error injection."""

    def __init__(
        self,
        name: str,
        pages: list[list[tuple[str, float]]],
        *,
        total_estimated: int | None = None,
        fail_on_page: int | None = None,
        force_trailing_cursor: bool = False,
    ) -> None:
        self.name = name
        self._pages = pages
        self._total_estimated = total_estimated
        self._fail_on_page = fail_on_page
        self._force_trailing_cursor = force_trailing_cursor
        self.calls: list[tuple[str | None, int, date | None]] = []

    async def search(
        self,
        plan: QueryPlan,
        cursor: str | None = None,
        limit: int = 100,
        since_date: date | None = None,
    ) -> Page[RawPaper]:
        page_idx = 0 if cursor is None else int(cursor)
        self.calls.append((cursor, limit, since_date))

        if self._fail_on_page is not None and page_idx == self._fail_on_page:
            raise SourceError(self.name, f"Simulated upstream failure on page {page_idx}")

        if page_idx >= len(self._pages):
            return Page(items=[], next_cursor=None, total_estimated=self._total_estimated)

        raw_entries = self._pages[page_idx][:limit]
        items = [
            RawPaper(
                source=self.name,
                external_id=paper_key,
                payload={"key": paper_key, "score": score},
            )
            for paper_key, score in raw_entries
        ]

        has_more = (page_idx + 1) < len(self._pages)
        next_cursor: str | None = str(page_idx + 1) if (has_more or self._force_trailing_cursor) else None
        est = self._total_estimated if self._total_estimated is not None else sum(len(p) for p in self._pages)
        return Page(items=items, next_cursor=next_cursor, total_estimated=est)

    def to_paper(self, raw: RawPaper) -> PaperIn:
        score = float(raw.payload["score"])
        key = str(raw.payload["key"])
        return PaperIn(
            title=f"Paper {key}",
            abstract=f"score={score:.4f}",
            first_published=date(2025, 1, 15),
            date_source=self.name,
            authors=[AuthorIn(name="Ada Lovelace")],
            doi=f"10.5555/{key}",
            source=self.name,
        )


def _score_from_abstract(paper: PaperIn) -> float:
    """Extract deterministic relevance cosine encoded in FakeSourceAdapter paper abstract."""
    if paper.abstract and paper.abstract.startswith("score="):
        return float(paper.abstract.split("=", 1)[1])
    return 0.0


def _make_plan(max_papers: int = 100) -> QueryPlan:
    return QueryPlan(
        intent="search",
        language="en",
        semantic_query="retrieval augmented generation benchmarks",
        source_queries={
            "arxiv": "retrieval augmented generation",
            "openalex": "retrieval augmented generation",
            "crossref": "retrieval augmented generation",
            "semantic_scholar": "retrieval augmented generation",
            "pubmed": "retrieval augmented generation",
        },
        max_papers=max_papers,
    )


# ---------------------------------------------------------------------------
# Pure budget & stop-condition helpers
# ---------------------------------------------------------------------------


def test_allocate_source_budgets_splits_1_5x_across_active_sources() -> None:
    sources = ["arxiv", "openalex", "crossref", "semantic_scholar", "pubmed"]
    budgets = allocate_source_budgets(max_papers=10_000, factor=1.5, sources=sources)

    assert set(budgets.keys()) == set(sources)
    assert sum(budgets.values()) == 15_000
    assert all(v == 3_000 for v in budgets.values())

    # Non-divisible total still sums accurately to int(max_papers * factor)
    uneven = allocate_source_budgets(max_papers=100, factor=1.5, sources=["arxiv", "openalex", "pubmed"])
    assert sum(uneven.values()) == 150
    assert all(v == 50 for v in uneven.values())

    odd = allocate_source_budgets(max_papers=10, factor=1.5, sources=["a", "b", "c", "d"])
    assert sum(odd.values()) == 15
    assert all(v >= 3 for v in odd.values())

    assert allocate_source_budgets(max_papers=100, factor=1.5, sources=[]) == {}


def test_should_stop_paging_allows_page_zero_and_enforces_20_percent_ratio_afterward() -> None:
    # Page 0 never stops early if non-empty, even if cosines are low
    assert should_stop_paging([0.10, 0.12, 0.05, 0.15], tau=0.35, min_relevant_ratio=0.20, page_index=0) is False

    # Page 1+: 1 / 10 relevant = 0.10 < 0.20 -> STOP
    low_rel = [0.50] + [0.10] * 9
    assert should_stop_paging(low_rel, tau=0.35, min_relevant_ratio=0.20, page_index=1) is True

    # Page 1+: 2 / 10 relevant = 0.20 >= 0.20 -> CONTINUE
    exact_threshold = [0.40, 0.35] + [0.10] * 8
    assert should_stop_paging(exact_threshold, tau=0.35, min_relevant_ratio=0.20, page_index=1) is False

    # Empty page on subsequent page -> STOP
    assert should_stop_paging([], tau=0.35, min_relevant_ratio=0.20, page_index=1) is True


def test_crawl_summary_fields_and_defaults() -> None:
    qid = uuid4()
    summary = CrawlSummary(
        query_id=qid,
        fetched_per_source={"arxiv": 120, "openalex": 200},
        unique_relevant_count=280,
        truncated=False,
        partial=False,
        failed_sources=[],
        version_num=1,
    )
    assert summary.query_id == qid
    assert summary.cache_hit is False
    assert summary.version_num == 1
    assert summary.unique_relevant_count == 280


# ---------------------------------------------------------------------------
# Streaming fan-out crawler engine tests
# ---------------------------------------------------------------------------


async def test_fanout_crawl_redistributes_unused_budget_from_exhausted_source() -> None:
    """When source A exhausts early (10 of 30 budget), source B gets the remaining 20 budget to hit max_papers."""
    plan = _make_plan(max_papers=40)
    # Total budget = int(40 * 1.5) = 60 -> initial split: arxiv=30, openalex=30.
    # arxiv only has 10 papers total (1 page of 10), leaving 20 unused budget.
    # openalex has 50 papers across 5 pages of 10; 10 overlap with arxiv or are below tau,
    # so openalex MUST fetch > 30 papers (using redistributed budget up to 50) to reach 40 unique relevant!
    arxiv_pages = [[(f"shared-{i}", 0.85) for i in range(10)]]
    openalex_pages = [
        [(f"shared-{i}", 0.85) for i in range(10)],  # duplicates of arxiv -> 0 new unique
        [(f"oa-p1-{i}", 0.80) for i in range(10)],  # +10 -> 20 unique
        [(f"oa-p2-{i}", 0.78) for i in range(10)],  # +10 -> 30 unique (initial 30 budget reached here!)
        [(f"oa-p3-{i}", 0.76) for i in range(10)],  # +10 -> 40 unique (requires redistributed budget!)
        [(f"oa-p4-{i}", 0.74) for i in range(10)],
    ]

    arxiv_adapter = FakeSourceAdapter("arxiv", arxiv_pages)
    openalex_adapter = FakeSourceAdapter("openalex", openalex_pages)
    assert isinstance(arxiv_adapter, SourceAdapter)

    seen_dois: set[str] = set()

    async def on_batch(papers: list[PaperIn]) -> int:
        for p in papers:
            if p.doi and _score_from_abstract(p) >= 0.35:
                seen_dois.add(p.doi)
        return len(seen_dois)

    qid = uuid4()
    summary = await run_fanout_crawl(
        query_id=qid,
        plan=plan,
        adapters=[arxiv_adapter, openalex_adapter],
        score_fn=_score_from_abstract,
        on_batch=on_batch,
        tau=0.35,
        min_relevant_ratio=0.20,
        budget_factor=1.5,
        page_size=10,
    )

    assert isinstance(summary, CrawlSummary)
    assert summary.query_id == qid
    assert summary.fetched_per_source["arxiv"] == 10
    assert summary.fetched_per_source["openalex"] >= 40
    assert summary.unique_relevant_count == 40
    assert summary.partial is False
    assert summary.failed_sources == []


async def test_fanout_crawl_enforces_d3_10k_cap_and_sets_truncated_flag() -> None:
    """Stops immediately once 10,000 unique relevant papers are collected (D3) and sets truncated=True."""
    plan = _make_plan(max_papers=10_000)

    # 5 sources, each offering 4 pages of 1,000 unique high-relevance papers (20,000 available > 10,000 cap).
    adapters = [
        FakeSourceAdapter(
            src,
            pages=[[(f"{src}-{p}-{i}", 0.90) for i in range(1_000)] for p in range(4)],
            total_estimated=4_000,
        )
        for src in ("arxiv", "openalex", "crossref", "semantic_scholar", "pubmed")
    ]

    seen_dois: set[str] = set()

    async def on_batch(papers: list[PaperIn]) -> int:
        for p in papers:
            if p.doi and _score_from_abstract(p) >= 0.35:
                if len(seen_dois) < 10_000:
                    seen_dois.add(p.doi)
        return len(seen_dois)

    summary = await run_fanout_crawl(
        query_id=uuid4(),
        plan=plan,
        adapters=adapters,
        score_fn=_score_from_abstract,
        on_batch=on_batch,
        tau=0.35,
        min_relevant_ratio=0.20,
        budget_factor=1.5,
        page_size=1_000,
    )

    assert summary.unique_relevant_count == 10_000
    assert summary.truncated is True
    # Should stop early without draining all 15,000 budget or 20,000 available papers
    assert sum(summary.fetched_per_source.values()) < 15_000


async def test_fanout_crawl_stops_paging_source_when_page2_relevance_drops_below_20_percent() -> None:
    plan = _make_plan(max_papers=100)
    # Page 0: high relevance (10/10 >= 0.35)
    # Page 1 (2nd page): only 1/10 >= 0.35 (10% < 20%) -> crawler must stop paging this source before Page 2!
    # Page 2: would have high relevance if fetched, proving it was never requested.
    pages = [
        [(f"p0-{i}", 0.85) for i in range(10)],
        [("p1-rel", 0.60)] + [(f"p1-low-{i}", 0.10) for i in range(9)],
        [(f"p2-{i}", 0.95) for i in range(10)],
    ]
    adapter = FakeSourceAdapter("openalex", pages)

    relevant: set[str] = set()

    async def on_batch(papers: list[PaperIn]) -> int:
        for p in papers:
            if p.doi and _score_from_abstract(p) >= 0.35:
                relevant.add(p.doi)
        return len(relevant)

    summary = await run_fanout_crawl(
        query_id=uuid4(),
        plan=plan,
        adapters=[adapter],
        score_fn=_score_from_abstract,
        on_batch=on_batch,
        tau=0.35,
        min_relevant_ratio=0.20,
        budget_factor=1.5,
        page_size=10,
    )

    assert len(adapter.calls) == 2  # Page 0 and Page 1 fetched; Page 2 never fetched
    assert summary.fetched_per_source["openalex"] == 20
    assert summary.unique_relevant_count == 11


async def test_fanout_crawl_isolates_failing_source_and_forwards_since_date() -> None:
    plan = _make_plan(max_papers=50)
    failing_arxiv = FakeSourceAdapter(
        "arxiv",
        pages=[[(f"ax-{i}", 0.90) for i in range(5)]],
        fail_on_page=0,
    )
    healthy_pubmed = FakeSourceAdapter(
        "pubmed",
        pages=[[(f"pm-{i}", 0.82) for i in range(8)]],
        total_estimated=8,
    )

    relevant: set[str] = set()

    async def on_batch(papers: list[PaperIn]) -> int:
        for p in papers:
            if p.doi and _score_from_abstract(p) >= 0.35:
                relevant.add(p.doi)
        return len(relevant)

    inc_date = date(2026, 6, 1)
    summary = await run_fanout_crawl(
        query_id=uuid4(),
        plan=plan,
        adapters=[failing_arxiv, healthy_pubmed],
        score_fn=_score_from_abstract,
        on_batch=on_batch,
        since_date=inc_date,
        page_size=10,
    )

    assert summary.partial is True
    assert summary.failed_sources == ["arxiv"]
    assert summary.fetched_per_source["pubmed"] == 8
    assert summary.unique_relevant_count == 8
    assert summary.truncated is False
    assert healthy_pubmed.calls[0][2] == inc_date


@pytest.mark.asyncio
async def test_worker_tasks_exposes_run_due_watches() -> None:
    assert callable(getattr(worker_tasks, "run_due_watches", None))


# ---------------------------------------------------------------------------
# VERIFY edge-case tests: check_local_coverage, execute_search_pipeline, SSE & worker
# ---------------------------------------------------------------------------


class _ScalarResultDouble:
    def __init__(self, value: Any, items: list[Any] | None = None) -> None:
        self._value = value
        self._items = items if items is not None else ([] if value is None else [value])

    def scalar(self) -> Any:
        return self._value

    def scalar_one_or_none(self) -> Any:
        return self._value

    def all(self) -> list[Any]:
        return list(self._items)

    def scalars(self) -> _ScalarResultDouble:
        return self


class _FakeCoverageSession:
    """Scripted AsyncSession double for check_local_coverage (count query + latest DatasetVersion query)."""

    def __init__(self, in_dataset_count: int, latest_version: DatasetVersion | None) -> None:
        self._in_dataset_count = in_dataset_count
        self._latest_version = latest_version
        self._step = 0

    async def execute(self, stmt: Any) -> _ScalarResultDouble:
        self._step += 1
        if self._step == 1:
            return _ScalarResultDouble(self._in_dataset_count)
        return _ScalarResultDouble(self._latest_version)


async def test_check_local_coverage_cache_hit_vs_ttl_expired_incremental_since_date() -> None:
    qid = uuid4()
    ref_now = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    settings = Settings(cache_ttl_hours=168, min_local_coverage=50)
    ver = DatasetVersion(
        id=42,
        query_id=qid,
        version_num=3,
        paper_count=85,
        sha256_manifest="a" * 64,
    )

    # 1. Never crawled (last_crawled_at=None) -> cache_hit=False, since_date=None
    q_never = Query(id=qid, raw_text="ml", fingerprint=b"1" * 32, plan=_make_plan().model_dump(), last_crawled_at=None)
    cov_never = await check_local_coverage(
        _FakeCoverageSession(0, None),  # type: ignore[arg-type]
        q_never,
        settings=settings,
        now=ref_now,
    )
    assert isinstance(cov_never, CoverageCheckResult)
    assert cov_never.cache_hit is False
    assert cov_never.since_date is None

    # 2. Within TTL (2 days old <= 7 days) AND count (85) >= min_local_coverage (50) -> CACHE HIT
    q_fresh = Query(
        id=qid,
        raw_text="ml",
        fingerprint=b"2" * 32,
        plan=_make_plan().model_dump(),
        last_crawled_at=ref_now - timedelta(days=2),
    )
    cov_hit = await check_local_coverage(
        _FakeCoverageSession(85, ver),  # type: ignore[arg-type]
        q_fresh,
        settings=settings,
        now=ref_now,
    )
    assert cov_hit.cache_hit is True
    assert cov_hit.in_dataset_count == 85
    assert cov_hit.latest_version_num == 3
    assert cov_hit.latest_version_id == 42
    assert cov_hit.since_date is None

    # 3. Within TTL (1 day old) BUT count (12) < min_local_coverage (50) -> cache miss, full crawl (since_date=None)
    cov_low_count = await check_local_coverage(
        _FakeCoverageSession(12, ver),  # type: ignore[arg-type]
        q_fresh,
        settings=settings,
        now=ref_now,
    )
    assert cov_low_count.cache_hit is False
    assert cov_low_count.since_date is None

    # 4. TTL expired (10 days old > 168h, timezone-naive timestamp) -> cache miss, incremental since_date!
    expired_dt_naive = datetime(2026, 6, 1, 8, 30)  # naive -> normalized to UTC
    q_expired = Query(
        id=qid,
        raw_text="ml",
        fingerprint=b"3" * 32,
        plan=_make_plan().model_dump(),
        last_crawled_at=expired_dt_naive,
    )
    cov_expired = await check_local_coverage(
        _FakeCoverageSession(120, ver),  # type: ignore[arg-type]
        q_expired,
        settings=settings,
        now=ref_now,
    )
    assert cov_expired.cache_hit is False
    assert cov_expired.in_dataset_count == 120
    assert cov_expired.since_date == date(2026, 6, 1)


async def test_fanout_crawl_empty_adapters_waiting_redistribution_and_budget_truncation() -> None:
    qid = uuid4()
    plan = _make_plan(max_papers=14)

    # 1. Empty adapters list returns immediately
    empty_summary = await run_fanout_crawl(
        query_id=qid,
        plan=plan,
        adapters=[],
        score_fn=_score_from_abstract,
        on_batch=AsyncMock(return_value=0),
    )
    assert empty_summary.unique_relevant_count == 0
    assert empty_summary.fetched_per_source == {}

    # 2. Fast source hits initial budget and waits on Condition while slow source returns empty page & redistributes
    class _DelayedEmptyAdapter(FakeSourceAdapter):
        async def search(
            self,
            plan: QueryPlan,
            cursor: str | None = None,
            limit: int = 100,
            since_date: date | None = None,
        ) -> Page[RawPaper]:
            await asyncio.sleep(0.03)
            return Page(items=[], next_cursor=None, total_estimated=0)

    fast_pages = [[(f"fast-{p}-{i}", 0.90) for i in range(6)] for p in range(4)]
    fast_adapter = FakeSourceAdapter("arxiv", fast_pages, total_estimated=24)
    slow_empty = _DelayedEmptyAdapter("openalex", [])

    seen: set[str] = set()
    progress_events: list[dict[str, Any]] = []
    source_progress_calls: list[tuple[str, str, int]] = []

    async def on_batch(papers: list[PaperIn]) -> int:
        for p in papers:
            if p.doi:
                seen.add(p.doi)
        return len(seen)

    async def on_src_prog(src: str, status: str, next_cur: str | None, fetched: int, err: str | None) -> None:
        source_progress_calls.append((src, status, fetched))

    async def on_prog(ev: dict[str, Any]) -> None:
        progress_events.append(ev)

    summary_wait = await run_fanout_crawl(
        query_id=qid,
        plan=plan,
        adapters=[fast_adapter, slow_empty],
        score_fn=_score_from_abstract,
        on_batch=on_batch,
        budget_factor=1.5,  # total budget = 21 -> fast=11, slow=10
        page_size=6,
        on_source_progress=on_src_prog,
        progress_cb=on_prog,
    )
    assert summary_wait.unique_relevant_count == 14
    assert summary_wait.fetched_per_source["arxiv"] >= 14
    assert summary_wait.fetched_per_source["openalex"] == 0
    assert any(ev["state"] == "crawling" for ev in progress_events)
    assert any(src == "arxiv" and st == "done" for src, st, _ in source_progress_calls)

    # 3a. initial_fetched > initial budget clamps budget up and exits cleanly without negative req_limit
    clamped_summary = await run_fanout_crawl(
        query_id=qid,
        plan=_make_plan(max_papers=10),
        adapters=[FakeSourceAdapter("crossref", pages=[[(f"c-{i}", 0.5) for i in range(5)]])],
        score_fn=_score_from_abstract,
        on_batch=AsyncMock(return_value=2),
        budget_factor=1.0,
        initial_fetched={"crossref": 12},
    )
    assert clamped_summary.fetched_per_source["crossref"] == 12

    # 3b. Source hits budget after fetching 1 page while estimated_total (500) > max_papers (10) -> truncated=True
    low_adapter = FakeSourceAdapter(
        "crossref",
        pages=[[(f"low-{i}", 0.45) for i in range(10)], [(f"low2-{i}", 0.45) for i in range(10)]],
        total_estimated=500,
    )
    summary_budget_trunc = await run_fanout_crawl(
        query_id=qid,
        plan=_make_plan(max_papers=10),
        adapters=[low_adapter],
        score_fn=_score_from_abstract,
        on_batch=AsyncMock(return_value=4),
        budget_factor=1.0,  # budget = 10 -> fetches page 0 (10 items), hits budget on loop 2!
        page_size=10,
    )
    assert summary_budget_trunc.truncated is True


class _InMemoryPipelineStore:
    """Shared state backing fake AsyncSession instances across execute_search_pipeline."""

    def __init__(self, query_obj: Query | None, jobs: list[CrawlJob] | None = None) -> None:
        self.query_obj = query_obj
        self.jobs: dict[int, CrawlJob] = {}
        self._next_job_id = 1
        for j in jobs or ():
            if j.id is None:
                j.id = self._next_job_id
            self._next_job_id = max(self._next_job_id, j.id + 1)
            self.jobs[j.id] = j
        self.relevant_count = 0
        self.commits = 0


class _FakePipelineSession:
    def __init__(self, store: _InMemoryPipelineStore) -> None:
        self._store = store
        self._pending_jobs: list[CrawlJob] = []

    async def get(self, model_cls: Any, ident: Any) -> Any:
        if model_cls is Query:
            if self._store.query_obj is not None and self._store.query_obj.id == ident:
                return self._store.query_obj
            return None
        if model_cls is CrawlJob:
            return self._store.jobs.get(int(ident))
        return None

    def add(self, obj: Any) -> None:
        if isinstance(obj, CrawlJob):
            self._pending_jobs.append(obj)

    async def flush(self) -> None:
        for job in self._pending_jobs:
            if job.id is None:
                job.id = self._store._next_job_id
                self._store._next_job_id += 1
            self._store.jobs[job.id] = job
        self._pending_jobs.clear()

    async def commit(self) -> None:
        await self.flush()
        self._store.commits += 1

    async def execute(self, stmt: Any, params: dict[str, Any] | None = None) -> _ScalarResultDouble:
        if params is not None and "tau" in params:
            return _ScalarResultDouble(self._store.relevant_count)
        return _ScalarResultDouble(None, items=list(self._store.jobs.values()))


def _make_session_factory(store: _InMemoryPipelineStore):
    @asynccontextmanager
    async def _factory():
        yield _FakePipelineSession(store)

    return _factory


async def test_execute_search_pipeline_not_found_cache_hit_and_full_resumable_crawl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert crawl_query is execute_search_pipeline
    embedder = DeterministicHashEmbedder(dim=384)
    qid = uuid4()

    # 1. Missing Query -> raises NotFoundError
    empty_store = _InMemoryPipelineStore(query_obj=None)
    with pytest.raises(NotFoundError):
        await execute_search_pipeline(_make_session_factory(empty_store), qid, [], embedder)

    # 2. Cache hit without existing DatasetVersion -> creates snapshot & emits ready
    q_cached = Query(
        id=qid,
        raw_text="rag",
        fingerprint=b"c" * 32,
        plan=_make_plan(max_papers=50).model_dump(),
        last_crawled_at=datetime.now(UTC),
    )
    cached_store = _InMemoryPipelineStore(query_obj=q_cached)
    monkeypatch.setattr(
        crawler_mod,
        "check_local_coverage",
        AsyncMock(
            return_value=CoverageCheckResult(
                cache_hit=True,
                in_dataset_count=64,
                latest_version_num=None,
                latest_version_id=None,
            )
        ),
    )
    monkeypatch.setattr(
        crawler_mod,
        "create_dataset_snapshot",
        AsyncMock(return_value=SimpleNamespace(id=99, version_num=1)),
    )
    cache_events: list[dict[str, Any]] = []
    hit_summary = await execute_search_pipeline(
        _make_session_factory(cached_store),
        qid,
        [],
        embedder,
        progress_cb=cache_events.append,
    )
    assert hit_summary.cache_hit is True
    assert hit_summary.unique_relevant_count == 64
    assert hit_summary.version_num == 1
    assert hit_summary.version_id == 99
    assert cache_events[-1]["state"] == "ready"
    assert cache_events[-1]["cache_hit"] is True

    # 3. Full crawl resuming unfinished CrawlJob cursor, updating job status, ranking & snapshotting
    resumable_job = CrawlJob(id=1, query_id=qid, source="arxiv", status="running", cursor="1", fetched=2, error=None)
    stale_done_job = CrawlJob(id=2, query_id=qid, source="openalex", status="done", cursor=None, fetched=4, error=None)
    q_live = Query(
        id=qid,
        raw_text="rag",
        fingerprint=b"d" * 32,
        plan=_make_plan(max_papers=20).model_dump(),
        last_crawled_at=None,
    )
    live_store = _InMemoryPipelineStore(query_obj=q_live, jobs=[resumable_job, stale_done_job])

    monkeypatch.setattr(
        crawler_mod,
        "check_local_coverage",
        AsyncMock(return_value=CoverageCheckResult(cache_hit=False, in_dataset_count=0, since_date=None)),
    )
    monkeypatch.setattr(crawler_mod, "discover_local_candidates", AsyncMock(return_value=0))

    upserted_batches: list[int] = []

    async def fake_upsert(session: Any, papers: list[PaperIn], emb: Any, query_id: UUID | None = None) -> list[Any]:
        upserted_batches.append(len(papers))
        live_store.relevant_count += len(papers)
        return []

    monkeypatch.setattr(crawler_mod, "upsert_papers", fake_upsert)
    monkeypatch.setattr(crawler_mod, "rank_query_dataset", AsyncMock(return_value=7))
    monkeypatch.setattr(
        crawler_mod,
        "create_dataset_snapshot",
        AsyncMock(return_value=SimpleNamespace(id=105, version_num=2)),
    )

    # arxiv resumes at cursor="1" (page 1 -> 3 items); openalex starts at cursor=None (page 0 -> 2 items);
    # pubmed creates a brand-new CrawlJob row and fails on page 0 -> partial=True isolation!
    arxiv_ad = FakeSourceAdapter("arxiv", pages=[[("ax-0", 0.9)], [("ax-1", 0.9), ("ax-2", 0.9), ("ax-3", 0.9)]])
    oa_ad = FakeSourceAdapter("openalex", pages=[[("oa-0", 0.88), ("oa-1", 0.85)]])
    pm_fail = FakeSourceAdapter("pubmed", pages=[[("pm-0", 0.8)]], fail_on_page=0)

    pipeline_events: list[dict[str, Any]] = []
    live_summary = await execute_search_pipeline(
        _make_session_factory(live_store),
        qid,
        [arxiv_ad, oa_ad, pm_fail],
        embedder,
        progress_cb=pipeline_events.append,
        page_size=10,
    )

    assert arxiv_ad.calls[0][0] == "1"  # resumed from saved CrawlJob cursor!
    assert oa_ad.calls[0][0] is None  # reset completed CrawlJob cursor
    assert sum(upserted_batches) == 5
    assert live_summary.unique_relevant_count == 7
    assert live_summary.partial is True
    assert live_summary.failed_sources == ["pubmed"]
    assert live_summary.version_num == 2
    assert live_summary.version_id == 105
    assert q_live.last_crawled_at is not None

    jobs_by_src = {j.source: j for j in live_store.jobs.values()}
    assert jobs_by_src["arxiv"].status == "done"
    assert jobs_by_src["arxiv"].fetched == 5  # 2 initial + 3 newly fetched
    assert jobs_by_src["openalex"].status == "done"
    assert jobs_by_src["pubmed"].status == "failed"
    assert jobs_by_src["pubmed"].error is not None

    states = [ev["state"] for ev in pipeline_events]
    assert "crawling" in states
    assert "indexing" in states
    assert states[-1] == "ready"


async def test_background_task_runner_sse_pubsub_dedup_failure_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = BackgroundTaskRunner()
    qid = uuid4()
    embedder = DeterministicHashEmbedder(dim=384)
    gate = asyncio.Event()
    forwarded: list[dict[str, Any]] = []

    async def scripted_pipeline(
        session_factory: Any,
        query_id: UUID,
        adapters: Any,
        emb: Any,
        *,
        reranker: Any = None,
        progress_cb: Any = None,
        force_refresh: bool = False,
        settings: Any = None,
    ) -> CrawlSummary:
        await progress_cb({"state": "crawling", "query_id": str(query_id), "paper_count": 12})
        await gate.wait()
        await progress_cb({"state": "ready", "query_id": str(query_id), "paper_count": 45, "version_num": 1})
        return CrawlSummary(query_id=query_id, unique_relevant_count=45, version_num=1, version_id=1)

    monkeypatch.setattr(worker_tasks, "execute_search_pipeline", scripted_pipeline)

    early_q = runner.subscribe(qid)

    async def async_cb(ev: dict[str, Any]) -> None:
        forwarded.append(ev)

    dummy_factory = _make_session_factory(_InMemoryPipelineStore(query_obj=None))
    task1 = runner.enqueue_crawl(
        session_factory=dummy_factory,
        query_id=qid,
        adapters=[],
        embedder=embedder,
        progress_cb=async_cb,
    )
    # Deduplicates concurrent enqueue for the same query_id while running
    task2 = runner.enqueue_crawl(
        session_factory=dummy_factory,
        query_id=qid,
        adapters=[],
        embedder=embedder,
    )
    assert task1 is task2
    assert runner.is_running(qid) is True

    first_ev = await asyncio.wait_for(early_q.get(), timeout=2.0)
    assert first_ev["state"] == "crawling"
    assert runner.get_latest_event(qid) == first_ev

    # Late subscriber immediately gets buffered latest event
    late_q = runner.subscribe(qid)
    replay_ev = late_q.get_nowait()
    assert replay_ev["state"] == "crawling"

    gate.set()
    result = await asyncio.wait_for(task1, timeout=2.0)
    assert result.unique_relevant_count == 45
    assert runner.is_running(qid) is False

    final_ev = await asyncio.wait_for(early_q.get(), timeout=2.0)
    assert final_ev["state"] == "ready"
    assert len(forwarded) == 2

    runner.unsubscribe(qid, early_q)
    runner.unsubscribe(qid, late_q)

    # Failure path publishes {"state": "failed"} to SSE subscribers
    qid_fail = uuid4()
    fail_q = runner.subscribe(qid_fail)

    async def failing_pipeline(*args: Any, **kwargs: Any) -> CrawlSummary:
        raise RuntimeError("simulated db disconnect")

    monkeypatch.setattr(worker_tasks, "execute_search_pipeline", failing_pipeline)
    fail_task = runner.enqueue_crawl(
        session_factory=dummy_factory,
        query_id=qid_fail,
        adapters=[],
        embedder=embedder,
    )
    with pytest.raises(RuntimeError, match="simulated db disconnect"):
        await fail_task
    err_ev = await asyncio.wait_for(fail_q.get(), timeout=2.0)
    assert err_ev["state"] == "failed"
    assert "simulated db disconnect" in err_ev["error"]
    runner.unsubscribe(qid_fail, fail_q)

    # Shutdown cancels active in-flight tasks cleanly
    qid_cancel = uuid4()
    never_event = asyncio.Event()

    async def hanging_pipeline(*args: Any, **kwargs: Any) -> CrawlSummary:
        await never_event.wait()
        return CrawlSummary(query_id=qid_cancel)

    monkeypatch.setattr(worker_tasks, "execute_search_pipeline", hanging_pipeline)
    cancel_task = runner.enqueue_crawl(
        session_factory=dummy_factory,
        query_id=qid_cancel,
        adapters=[],
        embedder=embedder,
    )
    await asyncio.sleep(0)
    assert runner.is_running(qid_cancel) is True
    await runner.shutdown()
    assert cancel_task.done() is True
    assert runner.is_running(qid_cancel) is False


async def test_worker_run_due_watches_pending_jobs_and_worker_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder = DeterministicHashEmbedder(dim=384)
    qid_ok = uuid4()
    qid_missing = uuid4()
    qid_err = uuid4()

    q_ok_row = Query(
        id=qid_ok,
        raw_text="watch ml",
        fingerprint=b"e" * 32,
        plan=_make_plan().model_dump(),
        last_crawled_at=datetime(2026, 6, 10, 9, 0, tzinfo=UTC),
    )
    prev_ver = DatasetVersion(id=10, query_id=qid_ok, version_num=1, paper_count=20, sha256_manifest="b" * 64)

    class _FakeWorkerSession:
        def __init__(self, pending_qids: list[UUID]) -> None:
            self._pending_qids = pending_qids

        async def get(self, model_cls: Any, ident: Any) -> Any:
            if model_cls is Query and ident in (qid_ok, qid_err):
                return q_ok_row
            return None

        async def execute(self, stmt: Any) -> _ScalarResultDouble:
            sql = str(stmt).lower()
            if "crawl_jobs" in sql:
                return _ScalarResultDouble(None, items=self._pending_qids)
            if "dataset_versions" in sql:
                return _ScalarResultDouble(prev_ver)
            return _ScalarResultDouble(None, items=[])

        async def commit(self) -> None:
            return None

    def _worker_factory(pending_qids: list[UUID] | None = None):
        @asynccontextmanager
        async def _ctx():
            yield _FakeWorkerSession(pending_qids or [])

        return _ctx

    # 1. No due watches -> returns []
    monkeypatch.setattr(worker_tasks, "_find_due_watches", AsyncMock(return_value=[]))
    assert await run_due_watches(_worker_factory(), adapters=[], embedder=embedder) == []

    # 2. Due watches: ok + missing query + failing pipeline, using default http client cleanup (adapters=None)
    monkeypatch.setattr(
        worker_tasks,
        "_find_due_watches",
        AsyncMock(return_value=[(1, qid_ok), (2, qid_missing), (3, qid_err)]),
    )
    fake_http = SimpleNamespace(aclose=AsyncMock())
    monkeypatch.setattr(worker_tasks, "ScholarlyHttpClient", lambda settings=None: fake_http)
    monkeypatch.setattr(worker_tasks, "build_default_adapters", lambda http, settings=None: [])

    pipeline_calls: list[tuple[UUID, date | None]] = []

    async def fake_watch_pipeline(
        factory: Any,
        query_id: UUID,
        adapters: Any,
        emb: Any,
        *,
        reranker: Any = None,
        force_refresh: bool = False,
        incremental_since: date | None = None,
        settings: Any = None,
    ) -> CrawlSummary:
        if query_id == qid_err:
            raise SourceError("arxiv", "watch timeout")
        pipeline_calls.append((query_id, incremental_since))
        return CrawlSummary(query_id=query_id, unique_relevant_count=25, version_num=2, version_id=11)

    monkeypatch.setattr(worker_tasks, "execute_search_pipeline", fake_watch_pipeline)
    expected_run = WatchRun(id=1, watch_id=1, version_id=11, new_papers_count=5)
    mock_delta = AsyncMock(return_value=expected_run)
    monkeypatch.setattr(worker_tasks, "record_watch_delta", mock_delta)

    watch_runs = await run_due_watches(_worker_factory(), adapters=None, embedder=embedder)
    assert len(watch_runs) == 1
    assert watch_runs[0].new_papers_count == 5
    assert pipeline_calls == [(qid_ok, date(2026, 6, 10))]
    mock_delta.assert_awaited_once()
    fake_http.aclose.assert_awaited_once()

    # 3. process_pending_crawl_jobs: empty vs pending with error isolation
    assert await process_pending_crawl_jobs(_worker_factory([]), adapters=[], embedder=embedder) == []

    fake_http2 = SimpleNamespace(aclose=AsyncMock())
    monkeypatch.setattr(worker_tasks, "ScholarlyHttpClient", lambda settings=None: fake_http2)
    summaries = await process_pending_crawl_jobs(
        _worker_factory([qid_ok, qid_err]),
        adapters=None,
        embedder=embedder,
    )
    assert len(summaries) == 1
    assert summaries[0].query_id == qid_ok
    fake_http2.aclose.assert_awaited_once()

    # 4. run_worker_loop runs 2 iterations and exits cleanly
    monkeypatch.setattr(worker_tasks, "_find_due_watches", AsyncMock(return_value=[]))
    stop_ev = asyncio.Event()
    await run_worker_loop(
        poll_interval_seconds=0.01,
        stop_event=stop_ev,
        max_iterations=2,
        session_factory=_worker_factory([]),
        adapters=[],
        embedder=embedder,
    )
