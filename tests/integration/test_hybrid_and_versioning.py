"""Integration spec tests for T-004: differential DB upsert, hybrid RRF search, S2 versioning & watches."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator, Sequence
from datetime import date
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from arxivlm.core.errors import NotFoundError
from arxivlm.core.schemas import AuthorIn, KeywordsPlan, PaperIn, QueryFilters, QueryPlan
from arxivlm.db.models import (
    Author,
    Base,
    DatasetVersion,
    DatasetVersionItem,
    Paper,
    PaperAuthor,
    Query,
    QueryResult,
    QueryWatch,
    WatchRun,
)
from arxivlm.db.session import create_engine
from arxivlm.export.versioning import create_dataset_snapshot, get_version_papers
from arxivlm.pipeline.embed import DeterministicHashEmbedder
from arxivlm.pipeline.index import upsert_papers
from arxivlm.pipeline.watch import create_or_update_watch, list_watches, record_watch_delta
from arxivlm.search.hybrid import discover_local_candidates, rank_query_dataset

pytestmark = pytest.mark.integration

_TRUNCATE_SQL = text(
    "TRUNCATE TABLE watch_runs, query_watches, dataset_version_items, dataset_versions, "
    "crawl_jobs, query_results, llm_usage, paper_authors, authors, queries, papers "
    "RESTART IDENTITY CASCADE"
)


class SpyEmbedder:
    """Wraps DeterministicHashEmbedder to count exact differential embedding invocations."""

    def __init__(self, dim: int = 384) -> None:
        self._inner = DeterministicHashEmbedder(dim=dim)
        self.dim = dim
        self.call_count = 0
        self.embedded_texts: list[str] = []

    def reset(self) -> None:
        self.call_count = 0
        self.embedded_texts.clear()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self.call_count += 1
        self.embedded_texts.extend(texts)
        return self._inner.embed_texts(texts)

    def embed_query(self, text_query: str) -> list[float]:
        return self._inner.embed_query(text_query)


class StubReranker:
    """Deterministic stub reranker for verifying top-k rerank_score persistence."""

    def rerank(self, query: str, items: Sequence[tuple[UUID, str]], top_n: int = 200) -> dict[UUID, float]:
        selected = list(items[:top_n])
        return {paper_id: round(1.0 - idx * 0.1, 4) for idx, (paper_id, _) in enumerate(selected)}


async def _make_query(session: AsyncSession, raw_text: str, plan: QueryPlan) -> Query:
    fp = hashlib.sha256(f"{raw_text}:{uuid4()}".encode()).digest()
    q = Query(raw_text=raw_text, fingerprint=fp, plan=plan.model_dump(mode="json"))
    session.add(q)
    await session.flush()
    return q


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    engine = create_engine()
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(_TRUNCATE_SQL)

    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session

    async with engine.begin() as conn:
        await conn.execute(_TRUNCATE_SQL)
    await engine.dispose()


async def test_upsert_papers_dedup_merge_differential_embed_and_query_links(
    db_session: AsyncSession,
) -> None:
    spy = SpyEmbedder(dim=384)
    plan = QueryPlan(intent="find retrieval papers", semantic_query="transformer scientific retrieval")
    q1 = await _make_query(db_session, "transformer retrieval", plan)
    q2 = await _make_query(db_session, "transformer retrieval follow-up", plan)

    # Duplicate pair across arXiv + Crossref (same DOI with different prefix/casing)
    paper_arxiv = PaperIn(
        title="Transformer Retrieval for Scientific Literature",
        abstract="Short preprint abstract.",
        first_published=date(2024, 1, 10),
        date_source="arxiv",
        authors=[AuthorIn(name="Alice Smith")],
        doi="https://doi.org/10.1000/XYZ-1",
        arxiv_id="2401.01234v2",
        source="arxiv",
    )
    paper_crossref = PaperIn(
        title="Transformer Retrieval for Scientific Literature",
        abstract="A significantly longer published journal abstract detailing transformer retrieval.",
        first_published=date(2024, 4, 20),
        date_source="crossref",
        authors=[AuthorIn(name="Smith, Alice")],
        doi="10.1000/xyz-1",
        openalex_id="W999",
        venue="Nature Machine Intelligence",
        source="crossref",
    )
    paper_pubmed = PaperIn(
        title="Graph Neural Networks in Molecular Discovery",
        abstract="Message passing neural networks for molecular property prediction.",
        first_published=date(2023, 6, 15),
        date_source="pubmed",
        authors=[AuthorIn(name="Bob Lee")],
        pmid="33445566",
        source="pubmed",
    )

    ids_round1 = await upsert_papers(
        db_session,
        [paper_arxiv, paper_crossref, paper_pubmed],
        spy,
        query_id=q1.id,
    )
    await db_session.commit()

    unique_ids = set(ids_round1)
    assert len(unique_ids) == 2
    assert len(spy.embedded_texts) == 2

    rows = (await db_session.execute(select(Paper))).scalars().all()
    assert len(rows) == 2
    by_doi = {r.doi: r for r in rows if r.doi}
    merged = by_doi["10.1000/xyz-1"]
    assert merged.first_published == date(2024, 1, 10)
    assert merged.abstract == paper_crossref.abstract
    assert set(merged.sources) == {"arxiv", "crossref"}
    assert merged.arxiv_id == "2401.01234"
    assert merged.openalex_id == "W999"
    assert merged.venue == "Nature Machine Intelligence"
    assert merged.embedding is not None

    q1_links = (await db_session.execute(select(QueryResult).where(QueryResult.query_id == q1.id))).scalars().all()
    assert {qr.paper_id for qr in q1_links} == unique_ids

    # Re-upserting unchanged papers must NOT call embed_texts at all (0 embeddings!)
    spy.reset()
    ids_round2 = await upsert_papers(
        db_session,
        [paper_crossref, paper_pubmed],
        spy,
        query_id=q2.id,
    )
    await db_session.commit()

    assert set(ids_round2) == unique_ids
    assert spy.call_count == 0
    assert spy.embedded_texts == []

    q2_links = (await db_session.execute(select(QueryResult).where(QueryResult.query_id == q2.id))).scalars().all()
    assert {qr.paper_id for qr in q2_links} == unique_ids

    # Updating abstract changes content_hash -> re-embeds ONLY the changed paper + merges min date
    spy.reset()
    paper_pubmed_updated = PaperIn(
        title="Graph Neural Networks in Molecular Discovery",
        abstract=(
            "Message passing neural networks for molecular property prediction with "
            "expanded benchmark evaluation across quantum chemistry datasets."
        ),
        first_published=date(2023, 5, 1),
        date_source="arxiv",
        pmid="33445566",
        s2_id="S2_777",
        source="semantic_scholar",
    )
    await upsert_papers(db_session, [paper_pubmed_updated], spy)
    await db_session.commit()

    assert len(spy.embedded_texts) == 1
    pm_row = (await db_session.execute(select(Paper).where(Paper.pmid == "33445566"))).scalar_one()
    assert pm_row.first_published == date(2023, 5, 1)
    assert pm_row.s2_id == "S2_777"
    assert "pubmed" in pm_row.sources and "semantic_scholar" in pm_row.sources

    # Title-hash dedup when no external IDs exist
    spy.reset()
    title_only_1 = PaperIn(
        title="Contrastive Learning for Multimodal Representations",
        abstract="Initial workshop version.",
        first_published=date(2022, 9, 1),
        authors=[AuthorIn(name="Nguyen, Minh")],
        source="openalex",
    )
    title_only_2 = PaperIn(
        title="contrastive learning for multimodal representations!",
        abstract="Extended conference version with full multimodal ablations.",
        first_published=date(2022, 7, 15),
        authors=[AuthorIn(name="Minh Nguyen")],
        openalex_id="W555",
        source="semantic_scholar",
    )
    await upsert_papers(db_session, [title_only_1], spy)
    await upsert_papers(db_session, [title_only_2], spy)
    await db_session.commit()

    all_papers = (await db_session.execute(select(Paper))).scalars().all()
    assert len(all_papers) == 3


async def test_hybrid_discovery_and_exact_rrf_ranking_with_filters_and_cap(
    db_session: AsyncSession,
) -> None:
    embedder = DeterministicHashEmbedder(dim=384)
    corpus = [
        PaperIn(
            title="Transformer Attention Language Models for Retrieval",
            abstract="Transformer self-attention improves dense and lexical language retrieval.",
            first_published=date(2019, 6, 1),
            doi="10.1000/p2019",
            source="arxiv",
        ),
        PaperIn(
            title="Scaling Transformer Attention in Language Models",
            abstract="Transformer attention mechanisms for large language models and retrieval.",
            first_published=date(2022, 3, 15),
            doi="10.1000/p2022a",
            source="arxiv",
        ),
        PaperIn(
            title="Multilingual Transformer Language Models with Self-Attention",
            abstract="Language models using transformer attention achieve strong multilingual retrieval.",
            first_published=date(2023, 8, 10),
            doi="10.1000/p2023a",
            source="openalex",
        ),
        PaperIn(
            title="Efficient Attention for Transformer Language Models",
            abstract="Flash transformer attention accelerates long-context language models.",
            first_published=date(2023, 11, 2),
            doi="10.1000/p2023b",
            source="crossref",
        ),
        PaperIn(
            title="Next-Generation Transformer Language Models",
            abstract="Transformer attention architectures for 2024 language models.",
            first_published=date(2024, 5, 20),
            doi="10.1000/p2024",
            source="arxiv",
        ),
        PaperIn(
            title="Coral Reef Calcification in Tropical Oceanography",
            abstract="Marine carbonate chemistry and benthic reef ecosystems.",
            first_published=date(2022, 7, 1),
            doi="10.1000/unrelated",
            source="pubmed",
        ),
    ]
    # Upsert corpus globally without linking query_id so discover_local_candidates must find them
    await upsert_papers(db_session, corpus, embedder, query_id=None)
    await db_session.commit()

    plan = QueryPlan(
        intent="transformer attention language models between 2021 and 2023",
        semantic_query="transformer attention language models retrieval",
        keywords=KeywordsPlan(must=["transformer", "attention"], should=["language", "models"]),
        filters=QueryFilters(year_from=2021, year_to=2023),
        max_papers=2,
    )
    query = await _make_query(db_session, "transformer attention language models", plan)
    q_vec = embedder.embed_query(plan.semantic_query)

    discovered = await discover_local_candidates(db_session, query.id, plan, q_vec, limit=2000)
    assert discovered >= 3

    in_ds_count = await rank_query_dataset(
        db_session,
        query.id,
        plan,
        q_vec,
        tau=0.20,
        reranker=StubReranker(),
    )
    await db_session.commit()

    # Capped strictly at plan.max_papers == 2, and restricted to 2021..2023
    assert in_ds_count == 2

    ranked_rows = (
        await db_session.execute(
            select(QueryResult, Paper)
            .join(Paper, Paper.id == QueryResult.paper_id)
            .where(QueryResult.query_id == query.id, QueryResult.in_dataset.is_(True))
            .order_by(QueryResult.rank.asc())
        )
    ).all()
    assert len(ranked_rows) == 2
    assert [qr.rank for qr, _ in ranked_rows] == [1, 2]

    for qr, paper in ranked_rows:
        assert paper.first_published is not None
        assert 2021 <= paper.first_published.year <= 2023
        assert qr.rrf_score is not None and qr.rrf_score > 0.0
        assert qr.cosine is not None
        assert qr.rerank_score is not None

    assert ranked_rows[0][0].rrf_score >= ranked_rows[1][0].rrf_score


async def test_s2_dataset_versioning_immutability_and_watch_delta(
    db_session: AsyncSession,
) -> None:
    embedder = DeterministicHashEmbedder(dim=384)
    plan = QueryPlan(
        intent="graph neural networks",
        semantic_query="graph neural networks message passing",
        keywords=KeywordsPlan(must=["graph", "neural"]),
        max_papers=100,
    )
    query = await _make_query(db_session, "graph neural networks", plan)
    q_vec = embedder.embed_query(plan.semantic_query)

    initial_papers = [
        PaperIn(
            title="Graph Neural Networks for Molecular Graphs",
            abstract="Message passing graph neural networks for chemistry.",
            first_published=date(2022, 4, 1),
            doi="10.1000/gnn-1",
            authors=[AuthorIn(name="Kipf, Thomas")],
            source="arxiv",
        ),
        PaperIn(
            title="Inductive Representation Learning on Large Graphs",
            abstract="Graph neural networks aggregate neighbor embeddings efficiently.",
            first_published=date(2021, 9, 12),
            doi="10.1000/gnn-2",
            authors=[AuthorIn(name="Hamilton, William")],
            source="openalex",
        ),
    ]
    await upsert_papers(db_session, initial_papers, embedder, query_id=query.id)
    count_v1 = await rank_query_dataset(db_session, query.id, plan, q_vec, tau=0.10)
    assert count_v1 == 2

    v1 = await create_dataset_snapshot(db_session, query.id)
    await db_session.commit()

    assert isinstance(v1, DatasetVersion)
    assert isinstance(v1.id, int)
    assert v1.version_num == 1
    assert v1.paper_count == 2
    assert len(v1.sha256_manifest) == 64
    assert all(ch in "0123456789abcdef" for ch in v1.sha256_manifest)

    v1_items = (
        (await db_session.execute(select(DatasetVersionItem).where(DatasetVersionItem.version_id == v1.id)))
        .scalars()
        .all()
    )
    assert len(v1_items) == 2

    v1_papers_before = await get_version_papers(db_session, query.id, version_num=1)
    assert len(v1_papers_before) == 2
    assert [p.rank for p in v1_papers_before] == [1, 2]

    # Configure and update saved watch query (S2)
    watch = await create_or_update_watch(db_session, query.id, interval_hours=168, enabled=True)
    assert isinstance(watch, QueryWatch)
    assert isinstance(watch.id, int)
    assert watch.interval_hours == 168
    assert watch.enabled is True

    watch_updated = await create_or_update_watch(db_session, query.id, interval_hours=24, enabled=False)
    assert watch_updated.id == watch.id
    assert watch_updated.interval_hours == 24
    assert watch_updated.enabled is False

    watch = await create_or_update_watch(db_session, query.id, interval_hours=48, enabled=True)
    run_initial = await record_watch_delta(db_session, watch.id, prev_version_id=None, new_version_id=v1.id)
    assert isinstance(run_initial, WatchRun)
    assert isinstance(run_initial.id, int)
    assert run_initial.new_papers_count == 2
    assert set(run_initial.new_paper_ids) == {p.id for p in v1_papers_before}

    # Incremental crawl adds 2 new papers -> create snapshot v2
    incremental_papers = [
        PaperIn(
            title="Spatiotemporal Graph Neural Networks for Traffic Forecasting",
            abstract="Graph neural networks with temporal message passing.",
            first_published=date(2024, 2, 10),
            doi="10.1000/gnn-3",
            source="arxiv",
        ),
        PaperIn(
            title="Expressive Power of Graph Neural Networks",
            abstract="Weisfeiler-Lehman hierarchy and message passing graph neural networks.",
            first_published=date(2024, 6, 5),
            doi="10.1000/gnn-4",
            source="crossref",
        ),
    ]
    new_ids = await upsert_papers(db_session, incremental_papers, embedder, query_id=query.id)
    count_v2 = await rank_query_dataset(db_session, query.id, plan, q_vec, tau=0.10)
    assert count_v2 == 4

    v2 = await create_dataset_snapshot(db_session, query.id)
    await db_session.commit()

    assert v2.version_num == 2
    assert v2.paper_count == 4
    assert len(v2.sha256_manifest) == 64
    assert v2.sha256_manifest != v1.sha256_manifest

    # Historical snapshot v1 must remain completely frozen!
    v1_papers_after = await get_version_papers(db_session, query.id, version_num=1)
    assert [p.id for p in v1_papers_after] == [p.id for p in v1_papers_before]
    assert [p.rank for p in v1_papers_after] == [p.rank for p in v1_papers_before]

    # Latest snapshot (version_num=None) matches v2
    latest_papers = await get_version_papers(db_session, query.id, version_num=None)
    v2_papers = await get_version_papers(db_session, query.id, version_num=2)
    assert len(latest_papers) == 4
    assert [p.id for p in latest_papers] == [p.id for p in v2_papers]
    assert [p.rank for p in latest_papers] == [1, 2, 3, 4]

    # Record incremental watch delta between v1 and v2
    run_delta = await record_watch_delta(db_session, watch.id, prev_version_id=v1.id, new_version_id=v2.id)
    await db_session.commit()

    assert isinstance(run_delta, WatchRun)
    assert run_delta.watch_id == watch.id
    assert run_delta.version_id == v2.id
    assert run_delta.new_papers_count == 2
    assert set(run_delta.new_paper_ids) == set(new_ids)

    watches = await list_watches(db_session)
    assert len(watches) == 1
    assert watches[0].id == watch.id
    assert watches[0].query_id == query.id
    assert watches[0].interval_hours == 48
    assert watches[0].enabled is True
    assert watches[0].latest_new_papers_count == 2


async def test_edge_cases_empty_batches_author_enrichment_and_unicode(
    db_session: AsyncSession,
) -> None:
    spy = SpyEmbedder(dim=384)
    # Empty batch in upsert_papers returns [] and never invokes embedder
    assert await upsert_papers(db_session, [], spy) == []
    assert spy.call_count == 0

    # list_watches on empty DB returns []
    assert await list_watches(db_session) == []

    # Matching existing DB row by stripped arXiv ID, missing abstract/DOI, citation_count max,
    # ORCID enrichment, more-complete author list replacement, and Vietnamese/Unicode titles
    p_v1 = PaperIn(
        title="Mô Hình Ngôn Ngữ Lớn Cho Truy Xuất Khoa Học",
        abstract=None,
        first_published=date(2024, 3, 10),
        date_source="semantic_scholar",
        arxiv_id="2403.54321v1",
        authors=[AuthorIn(name="Tran, Linh", orcid=None), AuthorIn(name="   ")],
        venue="arXiv preprint",
        citation_count=5,
        source="semantic_scholar",
    )
    ids_1 = await upsert_papers(db_session, [p_v1], spy)
    await db_session.commit()
    assert len(ids_1) == 1
    assert spy.call_count == 1

    # Second upsert matches by version-stripped arxiv_id, enriches DOI/PMID/venue/citations/authors+ORCID
    spy.reset()
    p_v2 = PaperIn(
        title="Mô Hình Ngôn Ngữ Lớn Cho Truy Xuất Khoa Học",
        abstract="Nghiên cứu hệ thống truy xuất lai kết hợp từ khóa và ngữ nghĩa cho văn bản khoa học.",
        first_published=date(2024, 3, 10),
        date_source="arxiv",
        doi="https://doi.org/10.5555/VN-LLM.2024",
        arxiv_id="2403.54321v3",
        pmid="99887766",
        authors=[
            AuthorIn(name="Linh Tran", orcid="0000-0002-1825-0097"),
            AuthorIn(name="An Nguyen", orcid="0000-0001-9999-8888"),
        ],
        venue="ACL 2024",
        citation_count=19,
        source="crossref",
    )
    ids_2 = await upsert_papers(db_session, [p_v2], spy)
    await db_session.commit()
    assert ids_2 == ids_1
    assert spy.call_count == 1  # abstract changed from None -> non-empty

    paper_row = await db_session.get(Paper, ids_1[0])
    assert paper_row is not None
    assert paper_row.arxiv_id == "2403.54321"
    assert paper_row.doi == "10.5555/vn-llm.2024"
    assert paper_row.pmid == "99887766"
    assert paper_row.date_source == "arxiv"  # tie-broken in favor of arxiv on equal date
    assert paper_row.venue == "ACL 2024"  # higher venue authority (crossref > semantic_scholar)
    assert paper_row.citation_count == 19

    pa_rows = (
        await db_session.execute(
            select(Author.display_name, Author.orcid, PaperAuthor.position)
            .join(PaperAuthor, PaperAuthor.author_id == Author.id)
            .where(PaperAuthor.paper_id == paper_row.id)
            .order_by(PaperAuthor.position.asc())
        )
    ).all()
    assert len(pa_rows) == 2
    assert pa_rows[0][1] == "0000-0002-1825-0097"
    assert pa_rows[1][1] == "0000-0001-9999-8888"


async def test_edge_cases_empty_candidates_tsquery_variants_and_not_found_errors(
    db_session: AsyncSession,
) -> None:
    embedder = DeterministicHashEmbedder(dim=384)
    empty_plan = QueryPlan(
        intent="a in the of",
        semantic_query="",
        keywords=KeywordsPlan(),
        max_papers=50,
    )
    empty_query = await _make_query(db_session, "empty candidate query", empty_plan)
    q_vec = embedder.embed_query("quantum")

    # limit <= 0 returns 0 immediately
    assert await discover_local_candidates(db_session, empty_query.id, empty_plan, q_vec, limit=0) == 0

    # rank_query_dataset on empty candidate set returns 0 cleanly
    assert await rank_query_dataset(db_session, empty_query.id, empty_plan, q_vec) == 0

    # get_version_papers before any snapshot exists raises NotFoundError
    with pytest.raises(NotFoundError):
        await get_version_papers(db_session, empty_query.id, version_num=None)

    # Empty dataset snapshot freezes 0 items with deterministic empty sha256 and returns []
    empty_snap = await create_dataset_snapshot(db_session, empty_query.id)
    await db_session.commit()
    assert empty_snap.version_num == 1
    assert empty_snap.paper_count == 0
    assert empty_snap.sha256_manifest == hashlib.sha256(b"").hexdigest()
    assert await get_version_papers(db_session, empty_query.id, version_num=1) == []

    # Unknown version_num or unknown query_id raises NotFoundError
    with pytest.raises(NotFoundError):
        await get_version_papers(db_session, empty_query.id, version_num=999)
    with pytest.raises(NotFoundError):
        await create_dataset_snapshot(db_session, uuid4())

    # Test should-only + exclude keywords & semantic fallback discovery + manifest formula
    await upsert_papers(
        db_session,
        [
            PaperIn(
                title="Quantum Error Correction with Surface Codes",
                abstract="Fault-tolerant quantum computing using topological surface codes.",
                first_published=date(2023, 5, 1),
                doi="10.1000/qec-surface",
                source="arxiv",
            ),
            PaperIn(
                title="Quantum Annealing for Portfolio Optimization",
                abstract="Adiabatic quantum annealing in finance.",
                first_published=date(2023, 6, 1),
                doi="10.1000/q-anneal",
                source="arxiv",
            ),
        ],
        embedder,
    )
    should_excl_plan = QueryPlan(
        intent="quantum surface codes without annealing",
        semantic_query="quantum error correction surface codes",
        keywords=KeywordsPlan(should=["quantum", "surface"], exclude=["annealing"]),
        max_papers=10,
    )
    q_should = await _make_query(db_session, "quantum surface -annealing", should_excl_plan)
    qv_should = embedder.embed_query(should_excl_plan.semantic_query)
    found = await discover_local_candidates(db_session, q_should.id, should_excl_plan, qv_should, limit=1)
    assert found == 1
    ranked = await rank_query_dataset(db_session, q_should.id, should_excl_plan, qv_should, tau=0.1)
    assert ranked == 1

    snap = await create_dataset_snapshot(db_session, q_should.id)
    papers_out = await get_version_papers(db_session, q_should.id, version_num=snap.version_num)
    assert len(papers_out) == 1
    db_p = await db_session.get(Paper, papers_out[0].id)
    assert db_p is not None
    expected_manifest = hashlib.sha256(f"{db_p.id}:{bytes(db_p.content_hash).hex()}:1".encode()).hexdigest()
    assert snap.sha256_manifest == expected_manifest


async def test_watch_idempotency_filtering_and_error_guards(
    db_session: AsyncSession,
) -> None:
    plan = QueryPlan(intent="watch test", semantic_query="diffusion models")
    q1 = await _make_query(db_session, "diffusion models", plan)
    q2 = await _make_query(db_session, "flow matching", plan)

    # Validation & NotFoundError guards
    with pytest.raises(ValueError, match="interval_hours"):
        await create_or_update_watch(db_session, q1.id, interval_hours=0)
    with pytest.raises(NotFoundError):
        await create_or_update_watch(db_session, uuid4(), interval_hours=24)

    # Idempotent updates on q1 must never create duplicate QueryWatch rows
    w_created = await create_or_update_watch(db_session, q1.id, interval_hours=72, enabled=True)
    assert w_created.next_run_at is not None
    w_disabled = await create_or_update_watch(db_session, q1.id, interval_hours=12, enabled=False)
    assert w_disabled.id == w_created.id
    assert w_disabled.interval_hours == 12
    assert w_disabled.enabled is False
    assert w_disabled.next_run_at is None
    w_reenabled = await create_or_update_watch(db_session, q1.id, interval_hours=36, enabled=True)
    assert w_reenabled.id == w_created.id
    assert w_reenabled.interval_hours == 36
    assert w_reenabled.enabled is True
    assert w_reenabled.next_run_at is not None

    # Create a second disabled watch on q2 to verify enabled_only filtering
    w2_disabled = await create_or_update_watch(db_session, q2.id, interval_hours=24, enabled=False)
    await db_session.commit()

    all_rows = (await db_session.execute(select(QueryWatch))).scalars().all()
    assert len(all_rows) == 2

    all_watches = await list_watches(db_session, enabled_only=False)
    assert [w.id for w in all_watches] == [w_created.id, w2_disabled.id]

    enabled_watches = await list_watches(db_session, enabled_only=True)
    assert [w.id for w in enabled_watches] == [w_created.id]

    # record_watch_delta NotFoundError guards
    v1 = await create_dataset_snapshot(db_session, q1.id)
    with pytest.raises(NotFoundError):
        await record_watch_delta(db_session, 999999, prev_version_id=None, new_version_id=v1.id)
    with pytest.raises(NotFoundError):
        await record_watch_delta(db_session, w_created.id, prev_version_id=None, new_version_id=999999)
    with pytest.raises(NotFoundError):
        await record_watch_delta(db_session, w_created.id, prev_version_id=999999, new_version_id=v1.id)
