"""Spec tests for T-001: pyproject.toml, core config/errors/schemas, SourceAdapter, and recall gate."""

from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import BaseModel, ValidationError
from pydantic_settings import BaseSettings

FORBIDDEN_PACKAGES = {"torch", "transformers", "scikit-learn", "sklearn", "redis"}


def _extract_dep_name(spec: str) -> str:
    name = re.split(r"[<>=!~\[\s;@]", spec.strip(), maxsplit=1)[0]
    return name.lower().replace("_", "-")


def test_pyproject_toml_contract(repo_root: Path) -> None:
    pyproject_path = repo_root / "pyproject.toml"
    assert pyproject_path.is_file(), "pyproject.toml must exist at repository root"

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project", {})
    assert project.get("name") == "arxivlm"
    assert project.get("requires-python") == ">=3.12"

    tool = data.get("tool", {})
    assert "ruff" in tool, "[tool.ruff] must be configured in pyproject.toml"
    assert "mypy" in tool, "[tool.mypy] must be configured in pyproject.toml"

    pytest_opts = tool.get("pytest", {}).get("ini_options", {})
    assert pytest_opts.get("asyncio_mode") == "auto"

    raw_markers: list[str] = pytest_opts.get("markers", [])
    marker_names = {m.split(":", maxsplit=1)[0].strip() for m in raw_markers}
    assert {"integration", "e2e"} <= marker_names

    all_dep_specs: list[str] = list(project.get("dependencies", []))
    for extra_deps in project.get("optional-dependencies", {}).values():
        all_dep_specs.extend(extra_deps)
    for group_deps in data.get("dependency-groups", {}).values():
        all_dep_specs.extend(d for d in group_deps if isinstance(d, str))

    declared_names = {_extract_dep_name(spec) for spec in all_dep_specs}
    forbidden_found = declared_names & FORBIDDEN_PACKAGES
    assert not forbidden_found, f"Forbidden dependencies found: {sorted(forbidden_found)}"


def test_recall_gate_placeholder(repo_root: Path) -> None:
    baseline_path = repo_root / "benchmarks" / "baseline.json"
    queries_path = repo_root / "benchmarks" / "recall_queries.json"
    script_path = repo_root / "scripts" / "check_recall.py"

    assert baseline_path.is_file(), "benchmarks/baseline.json must exist"
    assert queries_path.is_file(), "benchmarks/recall_queries.json must exist"
    assert script_path.is_file(), "scripts/check_recall.py must exist"

    json.loads(baseline_path.read_text(encoding="utf-8"))
    json.loads(queries_path.read_text(encoding="utf-8"))

    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"check_recall.py failed: {proc.stderr or proc.stdout}"


def test_settings_defaults(clean_env: pytest.MonkeyPatch) -> None:
    from arxivlm.core.config import Settings, get_settings

    assert issubclass(Settings, BaseSettings)
    settings = Settings(_env_file=None)

    # D2: single-user local bind
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000

    # D1: Gemini models via LiteLLM
    assert settings.llm_planner_model == "gemini/gemini-2.5-flash"
    assert settings.llm_answer_model == "gemini/gemini-2.5-pro"

    # D3: max 10,000 papers / 1.5x crawl budget / RAG top-k 150
    assert settings.max_papers == 10000
    assert settings.crawl_budget_factor == pytest.approx(1.5)
    assert settings.rag_top_k == 150

    # S3: Gemini cost guardrails
    assert settings.llm_max_tokens_per_query == 200000
    assert settings.llm_max_cost_usd_per_query == pytest.approx(0.50)
    assert settings.llm_daily_budget_usd == pytest.approx(5.00)

    # DB & API keys / contact
    assert settings.database_url == "postgresql+asyncpg://arxivlm:arxivlm@127.0.0.1:5432/arxivlm"
    assert isinstance(settings.contact_email, str)
    assert settings.gemini_api_key is None
    assert settings.openalex_api_key is None
    assert settings.s2_api_key is None
    assert settings.ncbi_api_key is None

    if hasattr(get_settings, "cache_clear"):
        get_settings.cache_clear()
    assert isinstance(get_settings(), Settings)


def test_settings_env_overrides(clean_env: pytest.MonkeyPatch) -> None:
    from arxivlm.core.config import Settings

    clean_env.setenv("ARXIVLM_MAX_PAPERS", "2500")
    clean_env.setenv("ARXIVLM_LLM_PLANNER_MODEL", "gemini/gemini-2.5-flash-lite")
    clean_env.setenv("ARXIVLM_CONTACT_EMAIL", "researcher@example.org")
    clean_env.setenv("GEMINI_API_KEY", "test-gemini-key")
    clean_env.setenv("OPENALEX_API_KEY", "test-oa-key")
    clean_env.setenv("S2_API_KEY", "test-s2-key")
    clean_env.setenv("NCBI_API_KEY", "test-ncbi-key")

    settings = Settings(_env_file=None)
    assert settings.max_papers == 2500
    assert settings.llm_planner_model == "gemini/gemini-2.5-flash-lite"
    assert settings.contact_email == "researcher@example.org"
    assert settings.gemini_api_key == "test-gemini-key"
    assert settings.openalex_api_key == "test-oa-key"
    assert settings.s2_api_key == "test-s2-key"
    assert settings.ncbi_api_key == "test-ncbi-key"


def test_core_logging_importable() -> None:
    import arxivlm.core.logging as core_logging

    assert core_logging is not None


def test_core_errors_hierarchy() -> None:
    from arxivlm.core.errors import (
        ArxivLMError,
        BudgetExceededError,
        NotFoundError,
        RateLimitError,
        SourceError,
        ValidationFallbackError,
    )

    assert issubclass(ArxivLMError, Exception)
    for err_cls in (
        SourceError,
        RateLimitError,
        BudgetExceededError,
        ValidationFallbackError,
        NotFoundError,
    ):
        assert issubclass(err_cls, ArxivLMError), f"{err_cls.__name__} must subclass ArxivLMError"

    src_err = SourceError("arxiv", "Atom feed timeout")
    assert src_err.source == "arxiv"
    assert "arxiv" in str(src_err) or "Atom feed timeout" in str(src_err)

    rl_default = RateLimitError("semantic_scholar")
    assert rl_default.source == "semantic_scholar"
    assert rl_default.retry_after is None

    rl_with_retry = RateLimitError("semantic_scholar", retry_after=12.5)
    assert rl_with_retry.source == "semantic_scholar"
    assert rl_with_retry.retry_after == pytest.approx(12.5)

    assert isinstance(BudgetExceededError("daily USD cap reached"), ArxivLMError)
    assert isinstance(ValidationFallbackError("invalid planner JSON"), ArxivLMError)
    assert isinstance(NotFoundError("query not found"), ArxivLMError)


def test_paper_and_page_schemas() -> None:
    from arxivlm.core.schemas import AuthorIn, Page, PaperIn, PaperOut, RawPaper

    author_default = AuthorIn(name="Vaswani, Ashish")
    assert author_default.name == "Vaswani, Ashish"
    assert author_default.orcid is None

    author_orcid = AuthorIn(name="Vaswani, Ashish", orcid="0000-0002-1825-0097")
    assert author_orcid.orcid == "0000-0002-1825-0097"

    raw = RawPaper(source="arxiv", external_id="1706.03762", payload={"title": "Attention"})
    assert raw.source == "arxiv"
    assert raw.external_id == "1706.03762"
    assert raw.payload == {"title": "Attention"}

    p_min = PaperIn(title="Attention Is All You Need")
    assert p_min.title == "Attention Is All You Need"
    assert p_min.abstract is None
    assert p_min.first_published is None
    assert p_min.date_source is None
    assert p_min.authors == []
    assert p_min.doi is None
    assert p_min.arxiv_id is None
    assert p_min.pmid is None
    assert p_min.openalex_id is None
    assert p_min.s2_id is None
    assert p_min.venue is None
    assert p_min.citation_count is None
    assert p_min.source == "unknown"

    p_full = PaperIn(
        title="Attention Is All You Need",
        abstract="The dominant sequence transduction models...",
        first_published=date(2017, 6, 12),
        date_source="arxiv",
        authors=[author_orcid],
        doi="10.48550/arxiv.1706.03762",
        arxiv_id="1706.03762",
        pmid="12345678",
        openalex_id="W2963403868",
        s2_id="204e3073870fae3d05bcbc2f6a8e263d9b72e776",
        venue="NeurIPS",
        citation_count=120000,
        source="arxiv",
    )
    assert p_full.first_published == date(2017, 6, 12)
    assert len(p_full.authors) == 1
    assert p_full.source == "arxiv"

    pid = uuid4()
    p_out = PaperOut(
        id=pid,
        title="Attention Is All You Need",
        abstract="Abstract text",
        first_published=date(2017, 6, 12),
        date_source="arxiv",
        authors=["Vaswani, Ashish"],
        doi="10.48550/arxiv.1706.03762",
        arxiv_id="1706.03762",
        pmid=None,
        venue="NeurIPS",
        citation_count=120000,
        sources=["arxiv", "openalex"],
    )
    assert p_out.id == pid
    assert p_out.rank is None
    assert p_out.rrf_score is None
    assert p_out.cosine is None

    p_out_ranked = PaperOut(
        id=pid,
        title="Attention Is All You Need",
        abstract=None,
        first_published=None,
        date_source=None,
        authors=[],
        doi=None,
        arxiv_id="1706.03762",
        pmid=None,
        venue=None,
        citation_count=None,
        sources=["arxiv"],
        rank=1,
        rrf_score=0.0327,
        cosine=0.94,
    )
    assert p_out_ranked.rank == 1
    assert p_out_ranked.rrf_score == pytest.approx(0.0327)
    assert p_out_ranked.cosine == pytest.approx(0.94)

    page_default = Page[RawPaper](items=[raw])
    assert page_default.items == [raw]
    assert page_default.next_cursor is None
    assert page_default.total_estimated is None

    page_paged = Page[PaperOut](items=[p_out], next_cursor="cursor-2", total_estimated=250)
    assert page_paged.next_cursor == "cursor-2"
    assert page_paged.total_estimated == 250


def test_query_plan_and_operational_schemas() -> None:
    from arxivlm.core.schemas import (
        CostSummary,
        DatasetVersionOut,
        KeywordsPlan,
        QueryFilters,
        QueryPlan,
        SearchStatus,
        WatchOut,
    )

    filters = QueryFilters()
    assert filters.year_from is None
    assert filters.year_to is None
    assert filters.types == ["article", "preprint"]

    kw = KeywordsPlan()
    assert kw.must == []
    assert kw.should == []
    assert kw.exclude == []

    plan = QueryPlan(
        intent="papers on RAG for medical QA",
        semantic_query="retrieval-augmented generation medical question answering",
    )
    assert plan.language == "en"
    assert plan.keywords == KeywordsPlan()
    assert plan.source_queries == {}
    assert plan.filters == QueryFilters()
    assert plan.max_papers == 10000

    plan_min_bound = QueryPlan(intent="narrow", semantic_query="narrow", max_papers=1)
    assert plan_min_bound.max_papers == 1

    with pytest.raises(ValidationError):
        QueryPlan(intent="zero", semantic_query="zero", max_papers=0)

    with pytest.raises(ValidationError):
        QueryPlan(intent="over cap", semantic_query="over cap", max_papers=10001)

    for model_cls in (SearchStatus, DatasetVersionOut, WatchOut, CostSummary):
        assert issubclass(model_cls, BaseModel)
        schema = model_cls.model_json_schema()
        assert schema.get("type") == "object"
        assert len(model_cls.model_fields) >= 2


async def test_source_adapter_protocol() -> None:
    from arxivlm.core.schemas import Page, PaperIn, QueryPlan, RawPaper
    from arxivlm.sources.base import SourceAdapter

    assert getattr(SourceAdapter, "_is_runtime_protocol", False) is True
    assert inspect.iscoroutinefunction(SourceAdapter.search)

    search_sig = inspect.signature(SourceAdapter.search)
    assert list(search_sig.parameters.keys()) == ["self", "plan", "cursor", "limit", "since_date"]
    assert search_sig.parameters["cursor"].default is None
    assert search_sig.parameters["limit"].default == 100
    assert search_sig.parameters["since_date"].default is None

    to_paper_sig = inspect.signature(SourceAdapter.to_paper)
    assert list(to_paper_sig.parameters.keys()) == ["self", "raw"]

    class DummyAdapter:
        name: str = "dummy"

        async def search(
            self,
            plan: QueryPlan,
            cursor: str | None = None,
            limit: int = 100,
            since_date: date | None = None,
        ) -> Page[RawPaper]:
            return Page(
                items=[
                    RawPaper(
                        source=self.name,
                        external_id="1",
                        payload={"title": plan.semantic_query},
                    )
                ],
                next_cursor=None,
                total_estimated=1,
            )

        def to_paper(self, raw: RawPaper) -> PaperIn:
            return PaperIn(title=str(raw.payload["title"]), source=raw.source)

    class IncompleteAdapter:
        name: str = "broken"

    adapter = DummyAdapter()
    assert isinstance(adapter, SourceAdapter)
    assert not isinstance(IncompleteAdapter(), SourceAdapter)

    plan = QueryPlan(intent="test", semantic_query="graph neural networks")
    page = await adapter.search(plan)
    assert len(page.items) == 1
    paper = adapter.to_paper(page.items[0])
    assert paper.title == "graph neural networks"
    assert paper.source == "dummy"


def test_vietnamese_unicode_and_mutable_defaults_edge_cases() -> None:
    from arxivlm.core.schemas import (
        AuthorIn,
        CostSummary,
        DatasetVersionOut,
        PaperIn,
        QueryPlan,
        SearchStatus,
        WatchOut,
    )

    vi_title = "Tổng quan các mô hình Truy xuất Tăng cường Sinh (RAG) cho Y sinh Tiếng Việt"
    vi_author = "Nguyễn, Văn Ánh"
    p1 = PaperIn(
        title=vi_title,
        abstract=None,
        doi=None,
        authors=[AuthorIn(name=vi_author)],
    )
    p2 = PaperIn(title="Second Paper")
    p2.authors.append(AuthorIn(name="Tran, Binh"))
    assert len(p1.authors) == 1, "Mutable default list must not leak across instances"

    restored = PaperIn.model_validate_json(p1.model_dump_json())
    assert restored.title == vi_title
    assert restored.authors[0].name == vi_author
    assert restored.abstract is None
    assert restored.doi is None

    vi_plan = QueryPlan(
        intent="Tìm bài báo về mô hình ngôn ngữ lớn trong chẩn đoán lâm sàng",
        language="vi",
        semantic_query="large language models clinical diagnosis",
    )
    vi_plan.keywords.must.append("clinical")
    fresh_plan = QueryPlan(intent="other", semantic_query="other")
    assert fresh_plan.keywords.must == []
    assert fresh_plan.filters.types == ["article", "preprint"]

    with pytest.raises(ValidationError):
        QueryPlan(intent="neg", semantic_query="neg", max_papers=-10)

    qid = uuid4()
    status = SearchStatus(query_id=qid, state="crawling", partial=True, paper_count=42)
    assert status.partial is True
    with pytest.raises(ValidationError):
        SearchStatus(query_id=qid, state="unknown_state")  # type: ignore[arg-type]

    now = datetime.now(tz=UTC)
    dv = DatasetVersionOut(
        id=1,
        query_id=qid,
        version_num=1,
        paper_count=42,
        sha256_manifest="a" * 64,
        created_at=now,
    )
    assert len(dv.sha256_manifest) == 64

    watch = WatchOut(id=1, query_id=qid, interval_hours=168, latest_new_papers_count=3)
    assert watch.enabled is True
    assert watch.latest_new_papers_count == 3

    cost = CostSummary(
        daily_cost_usd=0.12,
        total_cost_usd=1.45,
        total_prompt_tokens=15000,
        total_cached_tokens=8000,
        by_model={"gemini/gemini-2.5-flash": 0.12},
        by_operation={"plan": 0.12},
    )
    assert cost.daily_budget_usd == pytest.approx(5.0)
    assert cost.total_cached_tokens == 8000


def test_structured_logging_json_and_console_output(capsys: pytest.CaptureFixture[str]) -> None:
    from arxivlm.core.logging import configure_logging, get_logger

    configure_logging(level="INFO", json_logs=True)
    bound_logger = get_logger("arxivlm.verify", query_id="q-001", source="arxiv")
    bound_logger.info("crawl_page_done", fetched=100)

    captured = capsys.readouterr()
    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert payload["event"] == "crawl_page_done"
    assert payload["query_id"] == "q-001"
    assert payload["source"] == "arxiv"
    assert payload["fetched"] == 100
    assert payload["level"] == "info"

    configure_logging(level="DEBUG", json_logs=False)
    plain_logger = get_logger("arxivlm.console")
    plain_logger.debug("console_smoke_test")
    console_out = capsys.readouterr().out
    assert "console_smoke_test" in console_out
