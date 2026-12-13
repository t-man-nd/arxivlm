"""End-to-end FastAPI + Postgres/pgvector integration spec tests for T-006 (M5/M6, S1-S3)."""

from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import polars as pl
import pytest
from fastapi import FastAPI
from httpx import ASGITransport
from sqlalchemy import text

from arxivlm.api.main import app, create_app
from arxivlm.core.config import Settings
from arxivlm.core.schemas import AuthorIn, Page, PaperIn, QueryPlan, RawPaper
from arxivlm.db.models import Base
from arxivlm.db.session import create_engine, dispose_engine
from arxivlm.llm.client import LLMClient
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
