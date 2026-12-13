"""Unit spec tests for M3 dynamic 10k-cap streaming fan-out crawler and background worker."""

from __future__ import annotations

from datetime import date
from uuid import uuid4

import pytest
from arxivlm.pipeline.crawler import (
    CrawlSummary,
    allocate_source_budgets,
    run_fanout_crawl,
    should_stop_paging,
)
from arxivlm.worker import tasks as worker_tasks

from arxivlm.core.errors import SourceError
from arxivlm.core.schemas import AuthorIn, Page, PaperIn, QueryPlan, RawPaper
from arxivlm.sources.base import SourceAdapter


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
