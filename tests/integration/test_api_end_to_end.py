"""End-to-end FastAPI + Postgres/pgvector integration spec tests for T-006 (M5/M6, S1-S3)."""

from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import httpx
import polars as pl
import pytest
from fastapi import FastAPI
from httpx import ASGITransport
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from arxivlm.api.main import app, create_app
from arxivlm.core.config import Settings
from arxivlm.core.errors import RateLimitError, SourceError
from arxivlm.core.schemas import AuthorIn, Page, PaperIn, QueryPlan, RawPaper
from arxivlm.db.models import Base
from arxivlm.db.session import create_engine, dispose_engine
from arxivlm.llm.budget import record_usage
from arxivlm.llm.client import LLMClient
from arxivlm.llm.tools import compute_dataset_stats, count_by_year, get_papers, search_within
from arxivlm.pipeline.embed import DeterministicHashEmbedder

pytestmark = pytest.mark.integration

_TRUNCATE_SQL = text(
    "TRUNCATE TABLE watch_runs, query_watches, dataset_version_items, dataset_versions, "
    "crawl_jobs, query_results, llm_usage, paper_authors, authors, queries, papers "
    "RESTART IDENTITY CASCADE"
)


class MutableFakeAdapter:
    """In-memory deterministic SourceAdapter supporting incremental S2 watch crawl testing."""

    name: str = "arxiv"

    def __init__(self, initial_papers: list[PaperIn]) -> None:
        self._papers: list[PaperIn] = list(initial_papers)

    def add_paper(self, paper: PaperIn) -> None:
        self._papers.append(paper)

    async def search(
        self,
        plan: QueryPlan,
        cursor: str | None = None,
        limit: int = 100,
        since_date: date | None = None,
    ) -> Page[RawPaper]:
        _ = plan
        if cursor is not None:
            return Page[RawPaper](items=[], next_cursor=None, total_estimated=0)

        filtered = [
            p
            for p in self._papers
            if since_date is None or p.first_published is None or p.first_published >= since_date
        ]
        selected = filtered[:limit]
        raw_items = [
            RawPaper(
                source=self.name,
                external_id=p.arxiv_id or p.doi or p.title,
                payload=p.model_dump(mode="json"),
            )
            for p in selected
        ]
        return Page[RawPaper](items=raw_items, next_cursor=None, total_estimated=len(filtered))

    def to_paper(self, raw: RawPaper) -> PaperIn:
        return PaperIn.model_validate(raw.payload)


def _initial_fake_papers() -> list[PaperIn]:
    return [
        PaperIn(
            title="Machine Learning Research Trends and Foundation Model Survey",
            abstract=(
                "A comprehensive survey of machine learning research trends, neural architectures, "
                "and large scale representation learning benchmarks."
            ),
            first_published=date(2022, 5, 10),
            date_source="arxiv",
            authors=[AuthorIn(name="Linh Nguyen"), AuthorIn(name="David Kim")],
            doi="10.1000/ml.trends.2022.01",
            arxiv_id="2205.00001",
            venue="NeurIPS",
            citation_count=180,
            source="arxiv",
        ),
        PaperIn(
            title="Recent Advances in Machine Learning Survey and Optimization Methods",
            abstract=(
                "Empirical review of machine learning research trends across supervised, "
                "self-supervised, and reinforcement learning benchmarks."
            ),
            first_published=date(2023, 7, 20),
            date_source="arxiv",
            authors=[AuthorIn(name="Minh Tran"), AuthorIn(name="Linh Nguyen")],
            doi="10.1000/ml.trends.2023.02",
            arxiv_id="2307.00002",
            venue="ICML",
            citation_count=95,
            source="arxiv",
        ),
        PaperIn(
            title="Multilingual Machine Learning Research Trends in Scientific Discovery",
            abstract=(
                "Analysis of machine learning research trends, retrieval augmented generation, "
                "and scientific literature mining."
            ),
            first_published=date(2024, 2, 14),
            date_source="arxiv",
            authors=[AuthorIn(name="Sarah Chen")],
            doi="10.1000/ml.trends.2024.03",
            arxiv_id="2402.00003",
            venue="ICLR",
            citation_count=60,
            source="arxiv",
        ),
        PaperIn(
            title="Scalable Machine Learning Survey on Efficient Training and Inference",
            abstract=(
                "Survey of modern machine learning research trends focusing on quantization, "
                "distillation, and hardware-aware scaling."
            ),
            first_published=date(2024, 9, 5),
            date_source="arxiv",
            authors=[AuthorIn(name="Minh Tran"), AuthorIn(name="Elena Rossi")],
            doi="10.1000/ml.trends.2024.04",
            arxiv_id="2409.00004",
            venue="NeurIPS",
            citation_count=42,
            source="arxiv",
        ),
    ]


@pytest.fixture
async def clean_db() -> AsyncIterator[None]:
    await dispose_engine()
    engine = create_engine()
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(_TRUNCATE_SQL)
    await engine.dispose()

    yield

    await dispose_engine()
    cleanup_engine = create_engine()
    async with cleanup_engine.begin() as conn:
        await conn.execute(_TRUNCATE_SQL)
    await cleanup_engine.dispose()


async def test_fastapi_end_to_end_search_export_watch_versioning_ask_and_system_endpoints(
    clean_db: None,
    tmp_path: Path,
) -> None:
    _ = clean_db
    assert isinstance(app, FastAPI)

    settings = Settings(
        gemini_api_key=None,
        export_dir=str(tmp_path / "exports"),
        relevance_tau=0.15,
        min_local_coverage=50,
    )
    fake_adapter = MutableFakeAdapter(_initial_fake_papers())
    embedder = DeterministicHashEmbedder(dim=384)
    llm_client = LLMClient(settings=settings)

    test_app = create_app(
        settings=settings,
        adapters=[fake_adapter],
        embedder=embedder,
        llm_client=llm_client,
    )
    assert isinstance(test_app, FastAPI)

    async with httpx.AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        # 1. Health & readiness checks
        r_health = await client.get("/healthz")
        assert r_health.status_code == 200
        r_ready = await client.get("/readyz")
        assert r_ready.status_code == 200

        # 2. HTMX Web UI root page
        r_home = await client.get("/")
        assert r_home.status_code == 200
        assert "text/html" in r_home.headers.get("content-type", "")
        html_body = r_home.text
        assert "<form" in html_body.lower()
        assert "hx-post" in html_body or "hx-get" in html_body

        # 3. POST /search (Vietnamese query -> multilingual fallback plan -> crawl -> rank -> v1 snapshot)
        r_search = await client.post(
            "/search",
            json={"query": "Xu hướng nghiên cứu học máy", "max_papers": 100, "wait": True},
        )
        assert r_search.status_code in (200, 202)
        search_payload = r_search.json()
        qid = UUID(str(search_payload["query_id"]))

        # Ensure search pipeline reached "ready" state
        status_payload: dict[str, Any] = {}
        for _ in range(30):
            r_status = await client.get(f"/search/{qid}")
            assert r_status.status_code == 200
            status_payload = r_status.json()
            if status_payload.get("state") == "ready":
                break
            await asyncio.sleep(0.05)

        assert status_payload.get("state") == "ready"
        assert int(status_payload.get("paper_count", 0)) == 4

        # SSE progress endpoint
        r_events = await client.get(f"/search/{qid}/events")
        assert r_events.status_code == 200
        assert "text/event-stream" in r_events.headers.get("content-type", "")

        # Papers listing
        r_papers = await client.get(f"/search/{qid}/papers")
        assert r_papers.status_code == 200
        papers_body = r_papers.json()
        paper_items = papers_body["items"] if isinstance(papers_body, dict) and "items" in papers_body else papers_body
        assert len(paper_items) == 4

        # Pre-computed SQL stats & topic clusters
        r_stats = await client.get(f"/search/{qid}/stats")
        assert r_stats.status_code == 200
        stats_data = r_stats.json()
        assert isinstance(stats_data, dict) and len(stats_data) > 0

        # S2 Dataset versions (v1)
        r_versions_v1 = await client.get(f"/search/{qid}/versions")
        assert r_versions_v1.status_code == 200
        versions_v1 = r_versions_v1.json()
        v1_list = (
            versions_v1["versions"] if isinstance(versions_v1, dict) and "versions" in versions_v1 else versions_v1
        )
        assert len(v1_list) == 1
        assert v1_list[0]["version_num"] == 1
        assert v1_list[0]["paper_count"] == 4
        assert len(v1_list[0]["sha256_manifest"]) == 64

        # Polars Parquet export download
        r_parquet = await client.get(f"/search/{qid}/dataset", params={"format": "parquet"})
        assert r_parquet.status_code == 200
        df_v1_parquet = pl.read_parquet(io.BytesIO(r_parquet.content))
        assert df_v1_parquet.height == 4
        v1_titles = set(df_v1_parquet["title"].to_list())
        assert "Machine Learning Research Trends and Foundation Model Survey" in v1_titles

        # 4. S2 Watch creation, listing, incremental run -> version 2 + frozen v1 verification
        r_watch_create = await client.post(
            f"/queries/{qid}/watch",
            json={"interval_hours": 168},
        )
        assert r_watch_create.status_code in (200, 201)
        watch_obj = r_watch_create.json()
        watch_id = watch_obj["id"]
        assert watch_obj["interval_hours"] == 168

        r_watches = await client.get("/watches")
        assert r_watches.status_code == 200
        watches_payload = r_watches.json()
        watches_list = (
            watches_payload["watches"]
            if isinstance(watches_payload, dict) and "watches" in watches_payload
            else watches_payload
        )
        assert any(str(w["query_id"]) == str(qid) for w in watches_list)

        # New paper appears upstream -> run incremental watch
        fake_adapter.add_paper(
            PaperIn(
                title="New Breakthroughs in Machine Learning Research Trends and Agentic Reasoning",
                abstract=(
                    "New empirical study on machine learning research trends, agentic workflows, "
                    "and test-time compute scaling."
                ),
                first_published=datetime.now(UTC).date(),
                date_source="arxiv",
                authors=[AuthorIn(name="Quang Le")],
                doi="10.1000/ml.trends.new.05",
                arxiv_id="2612.00005",
                venue="ICML",
                citation_count=12,
                source="arxiv",
            )
        )

        r_watch_run = await client.post(f"/watches/{watch_id}/run")
        assert r_watch_run.status_code == 200
        watch_run_data = r_watch_run.json()
        assert int(watch_run_data["new_papers_count"]) >= 1

        r_versions_v2 = await client.get(f"/search/{qid}/versions")
        assert r_versions_v2.status_code == 200
        versions_v2 = r_versions_v2.json()
        v2_list = (
            versions_v2["versions"] if isinstance(versions_v2, dict) and "versions" in versions_v2 else versions_v2
        )
        version_nums = sorted(v["version_num"] for v in v2_list)
        assert version_nums == [1, 2]

        # Pinning version=1 returns the exact frozen 4-paper v1 dataset!
        r_dataset_v1_pinned = await client.get(
            f"/search/{qid}/dataset",
            params={"format": "jsonl", "version": 1},
        )
        assert r_dataset_v1_pinned.status_code == 200
        df_frozen_v1 = pl.read_ndjson(io.BytesIO(r_dataset_v1_pinned.content))
        assert df_frozen_v1.height == 4
        assert set(df_frozen_v1["title"].to_list()) == v1_titles

        # Latest (v2) dataset includes the newly discovered 5th paper
        r_dataset_v2 = await client.get(
            f"/search/{qid}/dataset",
            params={"format": "jsonl", "version": 2},
        )
        assert r_dataset_v2.status_code == 200
        df_v2 = pl.read_ndjson(io.BytesIO(r_dataset_v2.content))
        assert df_v2.height == 5

        # 5. Grounded Q&A via POST /ask
        r_ask = await client.post(
            "/ask",
            json={"query_id": str(qid), "question": "Có bao nhiêu bài theo từng năm?"},
        )
        assert r_ask.status_code == 200
        ask_data = r_ask.json()
        assert isinstance(ask_data.get("answer"), str) and len(ask_data["answer"].strip()) > 20
        assert isinstance(ask_data.get("stats_used"), dict) and len(ask_data["stats_used"]) > 0
        assert isinstance(ask_data.get("citations"), list) and len(ask_data["citations"]) >= 1

        # 6. S3 Cost guardrails summary & S1 Recall evaluation report
        r_cost = await client.get("/stats/cost")
        assert r_cost.status_code == 200
        cost_data = r_cost.json()
        assert "daily_cost_usd" in cost_data
        assert "daily_budget_usd" in cost_data

        r_recall = await client.get("/eval/recall")
        assert r_recall.status_code == 200
        recall_data = r_recall.json()
        assert isinstance(recall_data, dict)
        assert "metrics" in recall_data or "baseline" in recall_data


async def test_api_edge_cases_exports_404_budget_429_sql_tools_and_htmx_ui(
    clean_db: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = clean_db
    settings = Settings(
        gemini_api_key=None,
        export_dir=str(tmp_path / "exports_edge"),
        relevance_tau=0.15,
        min_local_coverage=2,
        llm_max_cost_usd_per_query=0.05,
        llm_daily_budget_usd=0.10,
    )
    fake_adapter = MutableFakeAdapter(_initial_fake_papers())
    embedder = DeterministicHashEmbedder(dim=384)

    test_app = create_app(
        settings=settings,
        adapters=[fake_adapter],
        embedder=embedder,
        llm_client=LLMClient(settings=settings),
    )

    @test_app.get("/_test/rate-limit")
    async def _raise_rate_limit() -> None:
        raise RateLimitError("arxiv", "Simulated upstream 429", retry_after=3.0)

    @test_app.get("/_test/source-error")
    async def _raise_source_error() -> None:
        raise SourceError("openalex", "Simulated upstream 502")

    unknown_qid = uuid4()

    async with httpx.AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        # 1. Domain exception mappings: 404 NotFoundError, 429 RateLimitError, 502 SourceError
        for path in (
            f"/search/{unknown_qid}",
            f"/search/{unknown_qid}/papers",
            f"/search/{unknown_qid}/stats",
            f"/search/{unknown_qid}/versions",
            f"/search/{unknown_qid}/dataset",
            f"/ui/workspace/{unknown_qid}",
        ):
            r_missing = await client.get(path)
            assert r_missing.status_code == 404

        assert (await client.post(f"/queries/{unknown_qid}/watch", json={"interval_hours": 24})).status_code == 404
        assert (await client.post("/watches/999999/run")).status_code == 404
        assert (
            await client.post("/ask", json={"query_id": str(unknown_qid), "question": "Missing query?"})
        ).status_code == 404
        assert (await client.get("/_test/rate-limit")).status_code == 429
        assert (await client.get("/_test/source-error")).status_code == 502

        # 2. Async background crawl (wait=False -> 202), then poll until ready, then cache-hit 200
        r_async = await client.post(
            "/search",
            json={
                "query": "Machine learning research trends",
                "year_from": 2022,
                "year_to": 2026,
                "max_papers": 50,
                "wait": False,
            },
        )
        assert r_async.status_code == 202
        qid = UUID(str(r_async.json()["query_id"]))

        for _ in range(40):
            st = (await client.get(f"/search/{qid}")).json()
            if st.get("state") == "ready":
                break
            await asyncio.sleep(0.05)
        assert st.get("state") == "ready"

        # Cache hit returns 200 immediately without re-crawling
        r_cached = await client.post(
            "/search",
            json={
                "query": "Machine learning research trends",
                "year_from": 2022,
                "year_to": 2026,
                "max_papers": 50,
                "wait": False,
            },
        )
        assert r_cached.status_code == 200
        assert r_cached.json()["state"] == "ready"

        # 3. CSV & JSONL API downloads, invalid format 422, unknown version 404, and paper sorting
        r_csv = await client.get(f"/search/{qid}/dataset", params={"format": "csv"})
        assert r_csv.status_code == 200
        assert "text/csv" in r_csv.headers.get("content-type", "")
        df_csv = pl.read_csv(io.BytesIO(r_csv.content))
        assert df_csv.height == 4

        r_jsonl = await client.get(f"/search/{qid}/dataset", params={"format": "jsonl"})
        assert r_jsonl.status_code == 200
        df_jsonl = pl.read_ndjson(io.BytesIO(r_jsonl.content))
        assert df_jsonl.height == 4

        r_bad_fmt = await client.get(f"/search/{qid}/dataset", params={"format": "xlsx"})
        assert r_bad_fmt.status_code == 422

        r_bad_ver = await client.get(f"/search/{qid}/papers", params={"version": 99})
        assert r_bad_ver.status_code == 404

        r_by_year = await client.get(f"/search/{qid}/papers", params={"sort": "year"})
        assert r_by_year.status_code == 200
        years_desc = [int(item["first_published"][:4]) for item in r_by_year.json()["items"]]
        assert years_desc == sorted(years_desc, reverse=True)

        r_by_cites = await client.get(f"/search/{qid}/papers", params={"sort": "citations"})
        assert r_by_cites.status_code == 200
        cites_desc = [int(item["citation_count"]) for item in r_by_cites.json()["items"]]
        assert cites_desc == sorted(cites_desc, reverse=True)

        # 4. Streaming /ask response (SSE chunk + done events)
        r_ask_stream = await client.post(
            "/ask",
            json={"query_id": str(qid), "question": "Summarize the top papers", "stream": True},
        )
        assert r_ask_stream.status_code == 200
        assert "text/event-stream" in r_ask_stream.headers.get("content-type", "")
        assert "event: chunk" in r_ask_stream.text
        assert "event: done" in r_ask_stream.text

        # 5. Direct SQL tools verification (search_within, get_papers, year bounds, pre-snapshot fallback)
        engine = create_engine()
        factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
        async with factory() as db:
            found = await search_within(db, qid, "quantization", limit=5, version_num=1)
            assert len(found) >= 1
            assert "Quantization" in found[0]["title"] or "quantization" in (found[0]["abstract"] or "").lower()
            assert await search_within(db, qid, "   ", limit=5) == []

            target_pid = found[0]["id"]
            fetched_papers = await get_papers(db, qid, [target_pid, "not-a-valid-uuid"], version_num=1)
            assert len(fetched_papers) == 1
            assert fetched_papers[0]["id"] == target_pid
            assert len(fetched_papers[0]["authors"]) >= 1
            assert await get_papers(db, qid, ["invalid-uuid-only"]) == []

            filtered_years = await count_by_year(db, qid, year_from=2023, year_to=2024, version_num=1)
            assert all(2023 <= row["year"] <= 2024 for row in filtered_years)

            # Delete snapshots temporarily on a separate query or test pre-snapshot live QueryResult path
            await db.execute(text("DELETE FROM dataset_versions WHERE query_id = :qid"), {"qid": qid})
            await db.commit()

            live_stats = await compute_dataset_stats(db, qid)
            assert live_stats["total_papers"] == 4
            assert len(await search_within(db, qid, "survey", limit=5)) >= 1
            assert len(await get_papers(db, qid, [target_pid])) == 1
        await engine.dispose()

        # Verify pre-snapshot live QueryResult fallback in GET /search/{id}/papers and /ui/workspace/{id}
        r_live_papers = await client.get(f"/search/{qid}/papers")
        assert r_live_papers.status_code == 200
        assert len(r_live_papers.json()["items"]) == 4

        r_live_ws = await client.get(f"/ui/workspace/{qid}")
        assert r_live_ws.status_code == 200
        assert "Machine Learning" in r_live_ws.text

        # Verify S1 /eval/recall delegation when arxivlm.eval.benchmark module is present
        fake_bench = SimpleNamespace(
            get_recall_report=lambda baseline_path, queries_path: {
                "status": "evaluated",
                "query_count": 1,
                "metrics": {"recall_at_20": 0.95, "ndcg_at_20": 0.91},
            }
        )
        monkeypatch.setitem(__import__("sys").modules, "arxivlm.eval.benchmark", fake_bench)
        r_delegated_recall = await client.get("/eval/recall")
        assert r_delegated_recall.status_code == 200
        assert r_delegated_recall.json()["status"] == "evaluated"
        assert r_delegated_recall.json()["metrics"]["recall_at_20"] == 0.95
        monkeypatch.delitem(__import__("sys").modules, "arxivlm.eval.benchmark", raising=False)

        # Re-snapshot via force_refresh search so v1 exists again on qid
        r_refresh = await client.post(
            "/search",
            json={
                "query": "Machine learning research trends",
                "year_from": 2022,
                "year_to": 2026,
                "max_papers": 50,
                "force_refresh": True,
                "wait": True,
            },
        )
        assert r_refresh.status_code == 200
        assert UUID(str(r_refresh.json()["query_id"])) == qid

        # 6. HTMX UI routes (/ui/search, /ui/workspace/{id}, /ui/queries/{id}/watch, /ui/ask)
        r_ui_search = await client.post(
            "/ui/search",
            data={
                "query": "Machine learning research trends",
                "year_from": "2022",
                "year_to": "2026",
                "max_papers": "50",
            },
        )
        assert r_ui_search.status_code == 200
        assert "text/html" in r_ui_search.headers.get("content-type", "")

        r_ui_ws = await client.get(f"/ui/workspace/{qid}")
        assert r_ui_ws.status_code == 200
        assert "Machine Learning" in r_ui_ws.text

        r_ui_watch = await client.post(f"/ui/queries/{qid}/watch", data={"interval_hours": "168"})
        assert r_ui_watch.status_code == 200
        assert "Watching" in r_ui_watch.text

        r_ui_ask = await client.post(
            "/ui/ask",
            data={"query_id": str(qid), "question": "What venues appear most often?", "version": "1"},
        )
        assert r_ui_ask.status_code == 200
        assert "NeurIPS" in r_ui_ask.text

    # 7. S3 BudgetExceededError -> HTTP 429 on POST /ask (and graceful alert on POST /ui/ask)
    keyed_settings = Settings(
        gemini_api_key="configured-test-key",
        export_dir=str(tmp_path / "exports_budget"),
        llm_max_cost_usd_per_query=0.05,
        llm_daily_budget_usd=0.10,
    )
    engine_b = create_engine()
    factory_b = async_sessionmaker(bind=engine_b, class_=AsyncSession, expire_on_commit=False)
    async with factory_b() as db_b:
        await record_usage(
            db_b,
            query_id=qid,
            operation="ask",
            model=keyed_settings.llm_answer_model,
            prompt_tokens=10_000,
            completion_tokens=2_000,
            cached_tokens=0,
            cost_usd=0.25,
            latency_ms=120,
        )
        await db_b.commit()
    await engine_b.dispose()

    budget_app = create_app(
        settings=keyed_settings,
        adapters=[fake_adapter],
        embedder=embedder,
        llm_client=LLMClient(settings=keyed_settings),
    )
    async with httpx.AsyncClient(
        transport=ASGITransport(app=budget_app),
        base_url="http://test",
    ) as b_client:
        r_over_budget = await b_client.post(
            "/ask",
            json={"query_id": str(qid), "question": "Does S3 block over-budget Gemini calls?"},
        )
        assert r_over_budget.status_code == 429
        assert r_over_budget.json().get("error") == "budget_exceeded"

        # Dataset download and SQL stats remain 100% available even when Gemini budget is exhausted!
        assert (await b_client.get(f"/search/{qid}/stats")).status_code == 200
        assert (await b_client.get(f"/search/{qid}/dataset", params={"format": "csv"})).status_code == 200

        r_ui_over = await b_client.post(
            "/ui/ask",
            data={"query_id": str(qid), "question": "UI budget check", "version": ""},
        )
        assert r_ui_over.status_code == 200
        assert "Budget Guardrail" in r_ui_over.text
