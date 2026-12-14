"""Offline unit spec tests for T-006: Polars export, SQL stats & numpy k-means tools, and grounded RAG answering."""

from __future__ import annotations

import inspect
import json
import os
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest

import arxivlm.export.dataset as export_dataset
import arxivlm.llm.answer as llm_answer
import arxivlm.llm.tools as llm_tools
from arxivlm.core.config import Settings
from arxivlm.core.errors import BudgetExceededError
from arxivlm.core.schemas import PaperOut
from arxivlm.export.dataset import (
    cleanup_expired_exports,
    export_query_dataset,
    write_papers_export,
)
from arxivlm.llm.answer import (
    AnswerResponse,
    answer_question,
    build_rag_context,
    extract_valid_citations,
)
from arxivlm.llm.tools import (
    build_topic_clusters_from_items,
    compute_dataset_stats,
    count_by_year,
    execute_stats_tool,
    get_papers,
    get_stats_tool_definitions,
    kmeans_numpy,
    search_within,
    source_distribution,
    top_authors,
    top_cited_papers,
    top_venues,
    topic_clusters,
)


def _sample_papers(count: int = 3) -> list[PaperOut]:
    """Build deterministic PaperOut fixtures for export and RAG unit tests."""
    papers: list[PaperOut] = []
    for idx in range(1, count + 1):
        papers.append(
            PaperOut(
                id=UUID(int=idx),
                title=f"Machine Learning Survey Part {idx}",
                abstract=f"Detailed empirical abstract for paper {idx} covering deep neural representations.",
                first_published=date(2021 + (idx % 4), (idx % 12) + 1, 15),
                date_source="arxiv",
                authors=[f"Alice Nguyen {idx}", f"Bob Tran {idx}"],
                doi=f"10.1234/ml.survey.{idx}",
                arxiv_id=f"2401.{idx:05d}",
                venue="NeurIPS" if idx % 2 == 1 else "ICML",
                citation_count=100 - idx,
                sources=["arxiv", "openalex"],
                rank=idx,
                rrf_score=round(1.0 / (60 + idx), 6),
                cosine=round(0.95 - idx * 0.001, 4),
                rerank_score=None,
            )
        )
    return papers


# ---------------------------------------------------------------------------
# 1. arxivlm.export.dataset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["parquet", "csv", "jsonl"])
def test_write_papers_export_formats_roundtrip_via_polars(
    tmp_path: Path,
    fmt: str,
) -> None:
    papers = _sample_papers(4)
    out_path = write_papers_export(papers, out_dir=tmp_path, stem="query_v1", fmt=fmt)  # type: ignore[arg-type]

    assert out_path.is_file()
    assert out_path.parent == tmp_path
    assert out_path.suffix == f".{fmt}"

    if fmt == "parquet":
        meta = pq.read_metadata(out_path)
        assert meta.num_rows == 4
        if meta.num_row_groups > 0 and meta.num_columns > 0:
            compression = meta.row_group(0).column(0).compression.upper()
            assert "ZSTD" in compression
        df = pl.read_parquet(out_path)
    elif fmt == "csv":
        df = pl.read_csv(out_path)
    else:
        df = pl.read_ndjson(out_path)

    assert df.height == 4
    for col in ("title", "doi", "first_published", "venue", "authors", "sources", "rank"):
        assert col in df.columns

    assert df["title"].to_list() == [p.title for p in papers]
    assert df["doi"].to_list() == [p.doi for p in papers]
    assert df["venue"].to_list() == [p.venue for p in papers]
    assert [int(r) for r in df["rank"].to_list()] == [p.rank for p in papers]
    assert [str(d)[:10] for d in df["first_published"].to_list()] == [str(p.first_published) for p in papers]

    first_authors_val = df["authors"].to_list()[0]
    if isinstance(first_authors_val, list):
        assert first_authors_val == papers[0].authors
    else:
        assert "Alice Nguyen 1" in str(first_authors_val)
        assert "Bob Tran 1" in str(first_authors_val)

    first_sources_val = df["sources"].to_list()[0]
    if isinstance(first_sources_val, list):
        assert first_sources_val == papers[0].sources
    else:
        assert "arxiv" in str(first_sources_val)
        assert "openalex" in str(first_sources_val)


def test_write_papers_export_empty_dataset(tmp_path: Path) -> None:
    out_parquet = write_papers_export([], out_dir=tmp_path, stem="empty_v1", fmt="parquet")
    out_csv = write_papers_export([], out_dir=tmp_path, stem="empty_v1", fmt="csv")
    out_jsonl = write_papers_export([], out_dir=tmp_path, stem="empty_v1", fmt="jsonl")

    assert pl.read_parquet(out_parquet).height == 0
    assert out_csv.is_file()
    assert out_jsonl.is_file()


def test_cleanup_expired_exports_deletes_only_files_older_than_ttl(tmp_path: Path) -> None:
    now_ts = 1_800_000_000.0
    expired_1 = tmp_path / "old_a.parquet"
    expired_2 = tmp_path / "old_b.jsonl"
    fresh = tmp_path / "fresh_c.csv"

    for path in (expired_1, expired_2, fresh):
        path.write_bytes(b"export-bytes")

    os.utime(expired_1, (now_ts - 25 * 3600, now_ts - 25 * 3600))
    os.utime(expired_2, (now_ts - 72 * 3600, now_ts - 72 * 3600))
    os.utime(fresh, (now_ts - 2 * 3600, now_ts - 2 * 3600))

    deleted = cleanup_expired_exports(tmp_path, ttl_hours=24, now_ts=now_ts)
    assert deleted == 2
    assert not expired_1.exists()
    assert not expired_2.exists()
    assert fresh.is_file()

    assert cleanup_expired_exports(tmp_path / "nonexistent", ttl_hours=24, now_ts=now_ts) == 0


async def test_export_query_dataset_supports_version_pinning_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qid = uuid4()
    v1_papers = _sample_papers(2)
    v2_papers = _sample_papers(3)
    calls: list[tuple[UUID, int | None]] = []

    async def _fake_get_version_papers(
        session: Any,
        query_id: UUID,
        version_num: int | None = None,
    ) -> list[PaperOut]:
        _ = session
        calls.append((query_id, version_num))
        return v1_papers if version_num == 1 else v2_papers

    monkeypatch.setattr(export_dataset, "get_version_papers", _fake_get_version_papers)
    settings = Settings(export_dir=str(tmp_path), gemini_api_key=None)
    dummy_session: Any = AsyncMock()

    p_v1 = await export_query_dataset(dummy_session, qid, fmt="parquet", version_num=1, settings=settings)
    p_latest = await export_query_dataset(dummy_session, qid, fmt="jsonl", version_num=None, settings=settings)

    assert calls == [(qid, 1), (qid, None)]
    assert pl.read_parquet(p_v1).height == 2
    assert pl.read_ndjson(p_latest).height == 3


# ---------------------------------------------------------------------------
# 2. arxivlm.llm.tools
# ---------------------------------------------------------------------------


def test_kmeans_numpy_pure_numpy_deterministic_and_clamps_k() -> None:
    assert "sklearn" not in sys.modules

    rng = np.random.default_rng(123)
    c0 = rng.normal(loc=[5.0, 0.0, 0.0], scale=0.05, size=(6, 3))
    c1 = rng.normal(loc=[0.0, 5.0, 0.0], scale=0.05, size=(4, 3))
    c2 = rng.normal(loc=[0.0, 0.0, 5.0], scale=0.05, size=(3, 3))
    vectors = np.vstack([c0, c1, c2]).astype(np.float32)

    labels_a, centroids_a = kmeans_numpy(vectors, k=3, seed=42, max_iter=25)
    labels_b, centroids_b = kmeans_numpy(vectors, k=3, seed=42, max_iter=25)

    assert labels_a.shape == (13,)
    assert centroids_a.shape == (3, 3)
    assert np.array_equal(labels_a, labels_b)
    assert np.allclose(centroids_a, centroids_b)

    # All points within each synthetic cluster receive identical cluster assignment
    assert len(set(labels_a[:6].tolist())) == 1
    assert len(set(labels_a[6:10].tolist())) == 1
    assert len(set(labels_a[10:].tolist())) == 1
    assert len({int(labels_a[0]), int(labels_a[6]), int(labels_a[10])}) == 3

    # Clamping k when k > len(vectors) or k < 1
    small = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    labels_clamped, centroids_clamped = kmeans_numpy(small, k=6, seed=42)
    assert centroids_clamped.shape == (2, 2)
    assert set(labels_clamped.tolist()) <= {0, 1}

    labels_one, centroids_one = kmeans_numpy(small, k=0, seed=42)
    assert centroids_one.shape == (1, 2)
    assert labels_one.tolist() == [0, 0]


def test_build_topic_clusters_from_items_sorts_by_size_and_picks_representatives() -> None:
    assert build_topic_clusters_from_items([], k=6) == []

    items: list[dict[str, Any]] = []
    # Cluster A: 7 recent papers near [1, 0, 0, 0]
    for idx in range(7):
        items.append(
            {
                "id": str(UUID(int=100 + idx)),
                "title": f"Transformer Agents {idx}",
                "doi": f"10.1000/agents.{idx}",
                "first_published": date(2024 + (idx % 2), 6, 1),
                "embedding": [1.0, 0.01 * idx, 0.0, 0.0],
            }
        )
    # Cluster B: 5 older papers near [0, 1, 0, 0]
    for idx in range(5):
        items.append(
            {
                "id": str(UUID(int=200 + idx)),
                "title": f"Classical SVM Baselines {idx}",
                "doi": f"10.1000/svm.{idx}",
                "first_published": date(2018 + (idx % 2), 3, 1),
                "embedding": [0.0, 1.0, 0.01 * idx, 0.0],
            }
        )

    clusters = build_topic_clusters_from_items(items, k=2)
    assert len(clusters) == 2
    assert clusters[0]["size"] == 7
    assert clusters[1]["size"] == 5
    assert sum(c["size"] for c in clusters) == 12
    assert sum(c["share_pct"] for c in clusters) == pytest.approx(100.0, abs=0.2)

    for cluster in clusters:
        assert isinstance(cluster["cluster_id"], int)
        assert 0.0 <= float(cluster["recent_share_pct"]) <= 100.0
        reps = cluster["representative_papers"]
        assert isinstance(reps, list)
        assert 1 <= len(reps) <= 5
        for rep in reps:
            assert "title" in rep
            assert "doi" in rep

    # Newer cluster should show higher recent_share_pct than older 2018-2019 cluster
    assert clusters[0]["recent_share_pct"] > clusters[1]["recent_share_pct"]


async def test_stats_tool_definitions_and_async_entrypoints_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defs = get_stats_tool_definitions()
    assert isinstance(defs, list)

    expected_names = {
        "count_by_year",
        "top_venues",
        "top_authors",
        "source_distribution",
        "top_cited_papers",
        "search_within",
        "get_papers",
        "topic_clusters",
    }
    defined_names: set[str] = set()
    for tool_def in defs:
        assert tool_def.get("type") == "function"
        fn = tool_def["function"]
        defined_names.add(fn["name"])
        assert isinstance(fn.get("description"), str) and fn["description"].strip()
        params = fn.get("parameters", {})
        assert params.get("type") == "object"
        props = params.get("properties", {})
        # Zero free-form SQL parameters permitted
        assert "sql" not in props
        assert "raw_sql" not in props

    assert defined_names == expected_names

    for fn_obj in (
        count_by_year,
        top_venues,
        top_authors,
        source_distribution,
        top_cited_papers,
        search_within,
        get_papers,
        topic_clusters,
        compute_dataset_stats,
    ):
        assert inspect.iscoroutinefunction(fn_obj)

    # Verify compute_dataset_stats aggregates SQL stats + topic clusters offline
    monkeypatch.setattr(llm_tools, "count_by_year", AsyncMock(return_value=[{"year": 2024, "count": 12}]))
    monkeypatch.setattr(llm_tools, "top_venues", AsyncMock(return_value=[{"venue": "NeurIPS", "count": 5}]))
    monkeypatch.setattr(llm_tools, "top_authors", AsyncMock(return_value=[{"author": "Alice", "count": 3}]))
    monkeypatch.setattr(llm_tools, "source_distribution", AsyncMock(return_value=[{"source": "arxiv", "count": 10}]))
    monkeypatch.setattr(
        llm_tools,
        "top_cited_papers",
        AsyncMock(return_value=[{"title": "Top Paper", "citation_count": 99}]),
    )
    monkeypatch.setattr(
        llm_tools,
        "topic_clusters",
        AsyncMock(return_value=[{"cluster_id": 0, "size": 12, "share_pct": 100.0, "recent_share_pct": 75.0}]),
    )

    stats = await compute_dataset_stats(AsyncMock(), uuid4(), version_num=1)
    assert isinstance(stats, dict)
    serialized = json.dumps(stats)
    assert "NeurIPS" in serialized
    assert "2024" in serialized


# ---------------------------------------------------------------------------
# 3. arxivlm.llm.answer
# ---------------------------------------------------------------------------


def test_build_rag_context_enforces_top_k_cap_and_formatting() -> None:
    many_papers = _sample_papers(205)
    # Give paper #180 a high rerank_score so it surfaces at [1]
    many_papers[179].rerank_score = 0.99

    context_text, citation_map = build_rag_context(many_papers, top_k=150)

    assert len(citation_map) == 150
    assert set(citation_map.keys()) == set(range(1, 151))
    assert citation_map[1].id == many_papers[179].id
    assert "[1] Machine Learning Survey Part 180" in context_text
    assert "10.1234/ml.survey.180" in context_text
    assert "[150]" in context_text
    assert "[151]" not in context_text
    assert "[205]" not in context_text


def test_extract_valid_citations_filters_hallucinated_indices_and_deduplicates() -> None:
    papers = _sample_papers(3)
    _, citation_map = build_rag_context(papers, top_k=3)

    answer_text = (
        "Recent benchmarks [2] extend earlier neural architectures [1], "
        "confirming [2] while hallucinating [99] and [0] and [4]."
    )
    citations = extract_valid_citations(answer_text, citation_map)

    assert len(citations) == 2
    assert citations[0]["title"] == papers[1].title
    assert citations[0]["doi"] == papers[1].doi
    assert 2 in citations[0].values()
    assert citations[1]["title"] == papers[0].title
    assert citations[1]["doi"] == papers[0].doi
    assert 1 in citations[1].values()


async def test_answer_question_keyless_fallback_vietnamese_and_english(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt_path = repo_root / "src" / "arxivlm" / "llm" / "prompts" / "answer.md"
    assert prompt_path.is_file()
    assert len(prompt_path.read_text(encoding="utf-8").strip()) > 50

    qid = uuid4()
    papers = _sample_papers(5)
    fake_stats = {
        "total_papers": 5,
        "by_year": [{"year": 2023, "count": 2}, {"year": 2024, "count": 3}],
        "top_venues": [{"venue": "NeurIPS", "count": 3}],
        "top_authors": [{"author": "Alice Nguyen 1", "count": 2}],
        "sources": [{"source": "arxiv", "count": 5}],
        "topic_clusters": [
            {
                "cluster_id": 0,
                "size": 5,
                "share_pct": 100.0,
                "recent_share_pct": 60.0,
                "representative_papers": [{"title": papers[0].title, "doi": papers[0].doi}],
            }
        ],
    }

    monkeypatch.setattr(llm_answer, "get_version_papers", AsyncMock(return_value=papers))
    monkeypatch.setattr(llm_answer, "compute_dataset_stats", AsyncMock(return_value=fake_stats))

    settings = Settings(gemini_api_key=None, rag_top_k=150)
    session: Any = AsyncMock()

    vi_resp = await answer_question(
        session,
        qid,
        "Xu hướng nghiên cứu học máy theo từng năm có bao nhiêu bài?",
        version_num=1,
        settings=settings,
    )
    assert isinstance(vi_resp, AnswerResponse)
    assert vi_resp.query_id == qid
    assert vi_resp.version_num == 1
    assert vi_resp.used_fallback is True
    assert "[1]" in vi_resp.answer
    assert len(vi_resp.citations) >= 1
    assert vi_resp.stats_used
    # Verify Vietnamese synthesis
    assert any(tok in vi_resp.answer.lower() for tok in ("bài", "năm", "thống kê", "dữ liệu", "cụm"))

    en_resp = await answer_question(
        session,
        qid,
        "What are the main publication trends by year?",
        version_num=1,
        settings=settings,
    )
    assert en_resp.used_fallback is True
    assert "[1]" in en_resp.answer
    assert len(en_resp.citations) >= 1
    assert any(tok in en_resp.answer.lower() for tok in ("paper", "year", "dataset", "cluster", "fallback"))


async def test_answer_question_llm_tool_calling_cache_control_and_citation_filtering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qid = uuid4()
    papers = _sample_papers(4)
    monkeypatch.setattr(llm_answer, "get_version_papers", AsyncMock(return_value=papers))
    monkeypatch.setattr(
        llm_answer,
        "compute_dataset_stats",
        AsyncMock(return_value={"by_year": [{"year": 2024, "count": 4}]}),
    )
    monkeypatch.setattr(
        llm_tools,
        "count_by_year",
        AsyncMock(return_value=[{"year": 2024, "count": 4}]),
    )

    recorded_calls: list[dict[str, Any]] = []

    class FakeLLMClient:
        def __init__(self, settings: Settings) -> None:
            self.settings = settings

        async def complete(
            self,
            session: Any,
            *,
            operation: str,
            messages: list[dict[str, Any]],
            model: str | None = None,
            query_id: UUID | None = None,
            **kwargs: Any,
        ) -> Any:
            _ = session
            recorded_calls.append(
                {
                    "operation": operation,
                    "messages": messages,
                    "model": model,
                    "query_id": query_id,
                    "kwargs": kwargs,
                }
            )
            if len(recorded_calls) == 1:
                tool_call = SimpleNamespace(
                    id="call_year_1",
                    type="function",
                    function=SimpleNamespace(
                        name="count_by_year",
                        arguments=json.dumps({}),
                    ),
                )
                msg = SimpleNamespace(content=None, tool_calls=[tool_call])
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

            final_msg = SimpleNamespace(
                content="In 2024 there were 4 papers, led by [1] and [2], while [999] is non-existent.",
                tool_calls=None,
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=final_msg)])

    settings = Settings(gemini_api_key="test-gemini-key", rag_top_k=50)
    fake_client: Any = FakeLLMClient(settings)

    resp = await answer_question(
        AsyncMock(),
        qid,
        "How many papers were published in 2024?",
        version_num=1,
        llm_client=fake_client,
        settings=settings,
    )

    assert resp.used_fallback is False
    assert resp.model == settings.llm_answer_model
    assert len(recorded_calls) == 2

    # Verify Gemini context caching metadata (cache_control) was attached to dataset context
    first_messages_dump = json.dumps(recorded_calls[0]["messages"], default=str)
    assert "cache_control" in first_messages_dump

    # Verify tool result was fed back and recorded in stats_used
    second_messages_dump = json.dumps(recorded_calls[1]["messages"], default=str)
    assert "count_by_year" in second_messages_dump or "call_year_1" in second_messages_dump
    assert "count_by_year" in json.dumps(resp.stats_used, default=str) or "2024" in json.dumps(
        resp.stats_used, default=str
    )

    # Valid citations [1], [2] retained; hallucinated [999] stripped
    assert len(resp.citations) == 2
    cited_titles = [c["title"] for c in resp.citations]
    assert cited_titles == [papers[0].title, papers[1].title]


# ---------------------------------------------------------------------------
# 4. Edge-case unit verification (Mode: VERIFY)
# ---------------------------------------------------------------------------


def test_write_papers_export_rejects_invalid_format_and_cleanup_skips_dotfiles(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported export format"):
        write_papers_export(_sample_papers(1), out_dir=tmp_path, stem="bad", fmt="xlsx")  # type: ignore[arg-type]

    now_ts = 1_800_000_000.0
    dotfile = tmp_path / ".gitkeep"
    dotfile.write_text("", encoding="utf-8")
    os.utime(dotfile, (now_ts - 500 * 3600, now_ts - 500 * 3600))

    assert cleanup_expired_exports(tmp_path, ttl_hours=1, now_ts=now_ts) == 0
    assert dotfile.exists()


def test_kmeans_numpy_and_topic_clusters_edge_cases() -> None:
    # Empty 2D matrix
    empty_labels, empty_centroids = kmeans_numpy(np.empty((0, 4), dtype=np.float32), k=4)
    assert empty_labels.shape == (0,)
    assert empty_centroids.shape == (0, 4)

    # Non-2D input rejected
    with pytest.raises(ValueError, match="2D"):
        kmeans_numpy(np.array([1.0, 2.0, 3.0], dtype=np.float32), k=2)

    # Identical duplicate vectors (zero-distance k-means++ & empty-cluster reassignment branch)
    identical = np.ones((5, 3), dtype=np.float32)
    dup_labels, dup_centroids = kmeans_numpy(identical, k=3, seed=7)
    assert dup_labels.shape == (5,)
    assert dup_centroids.shape == (3, 3)
    assert not np.isnan(dup_centroids).any()

    # Items with None embeddings, ISO string dates, int years, and None dates
    mixed_items: list[dict[str, Any]] = [
        {"id": "skip-none", "title": "No Embedding", "doi": None, "first_published": None, "embedding": None},
        {
            "id": "p1",
            "title": "ISO Date Paper",
            "doi": "10.1/iso",
            "first_published": "2024-04-10",
            "embedding": [1.0, 0.0],
        },
        {"id": "p2", "title": "Int Year Paper", "doi": "10.1/int", "first_published": 2022, "embedding": [0.98, 0.02]},
        {"id": "p3", "title": "Undated Paper", "doi": None, "first_published": None, "embedding": [0.0, 1.0]},
    ]
    clusters = build_topic_clusters_from_items(mixed_items, k=2, recent_cutoff_year=2023)
    assert sum(c["size"] for c in clusters) == 3

    undated_only = [
        {"id": "u1", "title": "Undated 1", "doi": None, "first_published": None, "embedding": [1.0, 0.0]},
        {"id": "u2", "title": "Undated 2", "doi": None, "first_published": "invalid", "embedding": [0.0, 1.0]},
    ]
    undated_clusters = build_topic_clusters_from_items(undated_only, k=2)
    assert len(undated_clusters) == 2
    assert all(c["recent_share_pct"] == 0.0 for c in undated_clusters)


async def test_execute_stats_tool_dispatches_all_tools_and_handles_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qid = uuid4()
    session: Any = AsyncMock()

    monkeypatch.setattr(llm_tools, "count_by_year", AsyncMock(return_value=[{"year": 2024, "count": 2}]))
    monkeypatch.setattr(llm_tools, "top_venues", AsyncMock(return_value=[{"venue": "ICML", "count": 2}]))
    monkeypatch.setattr(llm_tools, "top_authors", AsyncMock(return_value=[{"author": "Linh", "count": 2}]))
    monkeypatch.setattr(llm_tools, "source_distribution", AsyncMock(return_value=[{"source": "arxiv", "count": 2}]))
    monkeypatch.setattr(llm_tools, "top_cited_papers", AsyncMock(return_value=[{"title": "T", "citation_count": 10}]))
    monkeypatch.setattr(llm_tools, "search_within", AsyncMock(return_value=[{"title": "Match"}]))
    monkeypatch.setattr(llm_tools, "get_papers", AsyncMock(return_value=[{"id": str(UUID(int=1))}]))
    monkeypatch.setattr(llm_tools, "topic_clusters", AsyncMock(return_value=[{"cluster_id": 0, "size": 2}]))

    assert await execute_stats_tool(session, qid, "count_by_year", {"year_from": 2020, "year_to": 2025}) == [
        {"year": 2024, "count": 2}
    ]
    assert await execute_stats_tool(session, qid, "top_venues", {"limit": 5}) == [{"venue": "ICML", "count": 2}]
    assert await execute_stats_tool(session, qid, "top_authors", {"n": 5}) == [{"author": "Linh", "count": 2}]
    assert await execute_stats_tool(session, qid, "source_distribution", {}) == [{"source": "arxiv", "count": 2}]
    assert await execute_stats_tool(session, qid, "top_cited_papers", {"limit": 3}) == [
        {"title": "T", "citation_count": 10}
    ]
    assert await execute_stats_tool(session, qid, "search_within", {"text_query": "neural", "limit": 4}) == [
        {"title": "Match"}
    ]
    assert await execute_stats_tool(session, qid, "get_papers", {"paper_ids": [str(UUID(int=1))]}) == [
        {"id": str(UUID(int=1))}
    ]
    assert await execute_stats_tool(session, qid, "topic_clusters", {"k": 3}) == [{"cluster_id": 0, "size": 2}]

    unknown_res = await execute_stats_tool(session, qid, "drop_database_sql", {"sql": "DROP TABLE papers"})
    assert "error" in unknown_res


async def test_answer_question_empty_dataset_grouped_citations_and_budget_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qid = uuid4()
    empty_stats: dict[str, Any] = {
        "total_papers": 0,
        "by_year": [],
        "top_venues": [],
        "top_authors": [],
        "sources": [],
        "topic_clusters": [],
    }
    monkeypatch.setattr(llm_answer, "get_version_papers", AsyncMock(return_value=[]))
    monkeypatch.setattr(llm_answer, "compute_dataset_stats", AsyncMock(return_value=empty_stats))

    keyless_settings = Settings(gemini_api_key=None)
    empty_vi = await answer_question(AsyncMock(), qid, "Có bao nhiêu bài báo?", settings=keyless_settings)
    assert empty_vi.used_fallback is True
    assert empty_vi.citations == []
    assert "0 bài" in empty_vi.answer

    empty_en = await answer_question(AsyncMock(), qid, "How many papers exist?", settings=keyless_settings)
    assert empty_en.used_fallback is True
    assert empty_en.citations == []
    assert "0 papers" in empty_en.answer

    # Multi-citation bracket group [1, 2, 888] & BudgetExceededError propagation
    papers = _sample_papers(2)
    monkeypatch.setattr(llm_answer, "get_version_papers", AsyncMock(return_value=papers))
    monkeypatch.setattr(llm_answer, "compute_dataset_stats", AsyncMock(return_value={"total_papers": 2}))

    class GroupedCitationClient:
        settings = Settings(gemini_api_key="fake-key")

        async def complete(self, session: Any, **kwargs: Any) -> Any:
            _ = (session, kwargs)
            return {
                "choices": [
                    {
                        "message": {
                            "content": [{"type": "text", "text": "Combined evidence [1, 2, 888] supports this."}],
                            "tool_calls": None,
                        }
                    }
                ]
            }

    grouped_resp = await answer_question(
        AsyncMock(),
        qid,
        "Summarize combined evidence",
        llm_client=GroupedCitationClient(),  # type: ignore[arg-type]
        settings=Settings(gemini_api_key="fake-key"),
    )
    assert [c["index"] for c in grouped_resp.citations] == [1, 2]
    assert "[1, 2]" in grouped_resp.answer
    assert "888" not in grouped_resp.answer

    class OverBudgetClient:
        settings = Settings(gemini_api_key="fake-key")

        async def complete(self, session: Any, **kwargs: Any) -> Any:
            _ = (session, kwargs)
            raise BudgetExceededError("Daily Gemini budget exceeded ($5.00)")

    with pytest.raises(BudgetExceededError, match="Daily Gemini budget exceeded"):
        await answer_question(
            AsyncMock(),
            qid,
            "Will this exceed budget?",
            llm_client=OverBudgetClient(),  # type: ignore[arg-type]
            settings=Settings(gemini_api_key="fake-key"),
        )
