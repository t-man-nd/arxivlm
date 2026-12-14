"""System health/readiness, S3 cost summary, S1 recall benchmark report, and Jinja2 + HTMX Web UI routes."""

from __future__ import annotations

import html
import importlib
import inspect
import json
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Form, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy import select, text

from arxivlm.api.deps import ContainerDep, SessionDep
from arxivlm.api.routers.search import _load_live_in_dataset_papers, build_search_status
from arxivlm.core.errors import BudgetExceededError, NotFoundError
from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import CostSummary, PaperOut, QueryFilters
from arxivlm.db.models import DatasetVersion, Query
from arxivlm.export.versioning import get_version_papers
from arxivlm.llm.answer import answer_question
from arxivlm.llm.budget import get_cost_summary
from arxivlm.llm.tools import compute_dataset_stats
from arxivlm.pipeline.crawler import CoverageCheckResult, check_local_coverage
from arxivlm.pipeline.planner import get_or_create_planned_query
from arxivlm.pipeline.watch import create_or_update_watch, list_watches

logger = get_logger(__name__)

router = APIRouter(tags=["system"])


def _locate_benchmarks_dir() -> Path:
    cur = Path(__file__).resolve()
    for parent in cur.parents:
        candidate = parent / "benchmarks"
        if candidate.is_dir():
            return candidate
    return Path("benchmarks")


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe requiring zero external I/O."""
    return {"status": "ok", "service": "arxivlm"}


@router.get("/readyz", response_model=None)
async def readyz(
    container: ContainerDep,
) -> dict[str, str] | JSONResponse:
    """Readiness probe verifying PostgreSQL connectivity."""
    factory = container.get_session_factory()
    try:
        async with factory() as session:
            await session.execute(text("SELECT 1"))
        return {"status": "ready", "database": "ok"}
    except Exception as exc:
        logger.error("readyz_db_failed", error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unready", "database": "error", "detail": str(exc)},
        )


@router.get("/stats/cost", response_model=CostSummary)
async def stats_cost(
    session: SessionDep,
    container: ContainerDep,
) -> CostSummary:
    """Return aggregated Gemini / LiteLLM token and USD spend against daily budget caps (S3)."""
    return await get_cost_summary(session, settings=container.settings)


@router.get("/eval/recall")
async def eval_recall() -> dict[str, Any]:
    """Return latest Recall@K / nDCG@K evaluation report against ``benchmarks/baseline.json`` (S1)."""
    bench_dir = _locate_benchmarks_dir()
    baseline_path = bench_dir / "baseline.json"
    queries_path = bench_dir / "recall_queries.json"

    baseline_data: dict[str, Any] = {"version": 1, "status": "missing", "metrics": {}}
    if baseline_path.is_file():
        try:
            loaded = json.loads(baseline_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                baseline_data = loaded
        except ValueError:
            pass

    queries_list: list[Any] = []
    if queries_path.is_file():
        try:
            q_doc = json.loads(queries_path.read_text(encoding="utf-8"))
            if isinstance(q_doc, dict) and isinstance(q_doc.get("queries"), list):
                queries_list = q_doc["queries"]
        except ValueError:
            pass

    # Auto-delegate to arxivlm.eval.benchmark once T-007 introduces the full evaluator
    try:
        bench_mod = importlib.import_module("arxivlm.eval.benchmark")
    except ModuleNotFoundError:
        bench_mod = None

    if bench_mod is not None:
        for fn_name in (
            "get_recall_report",
            "evaluate_recall_benchmark",
            "run_recall_benchmark",
            "evaluate_benchmark",
        ):
            fn = getattr(bench_mod, fn_name, None)
            if not callable(fn):
                continue
            try:
                sig = inspect.signature(fn)
                call_kwargs: dict[str, Any] = {}
                if "baseline_path" in sig.parameters:
                    call_kwargs["baseline_path"] = baseline_path
                if "queries_path" in sig.parameters:
                    call_kwargs["queries_path"] = queries_path
                required_unfilled = [
                    p
                    for name, p in sig.parameters.items()
                    if name not in call_kwargs
                    and p.default is inspect.Parameter.empty
                    and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                if required_unfilled:
                    continue
                res = fn(**call_kwargs)
                if inspect.isawaitable(res):
                    res = await res
                payload: dict[str, Any]
                if hasattr(res, "model_dump"):
                    dumped = res.model_dump(mode="json")
                    if not isinstance(dumped, dict):
                        continue
                    payload = dict(dumped)
                elif isinstance(res, dict):
                    payload = dict(res)
                else:
                    continue
                payload.setdefault("baseline", baseline_data)
                if "metrics" not in payload and isinstance(baseline_data.get("metrics"), dict):
                    payload["metrics"] = baseline_data["metrics"]
                return payload
            except Exception as exc:
                logger.warning("eval_recall_delegate_error", fn=fn_name, error=str(exc))

    return {
        "status": baseline_data.get("status", "ok"),
        "version": baseline_data.get("version", 1),
        "tolerance": baseline_data.get("tolerance", 0.005),
        "query_count": len(queries_list),
        "metrics": baseline_data.get("metrics", {}),
        "baseline": baseline_data,
    }


@router.get("/", response_class=HTMLResponse)
async def index_page(
    request: Request,
    container: ContainerDep,
) -> Response:
    """Serve the single-user Jinja2 + HTMX scientific search, analytics, and Q&A interface."""
    cost = CostSummary(daily_budget_usd=container.settings.llm_daily_budget_usd)
    watches_data: list[dict[str, Any]] = []
    recent_queries: list[dict[str, Any]] = []

    try:
        factory = container.get_session_factory()
        async with factory() as session:
            cost = await get_cost_summary(session, settings=container.settings)
            watches = await list_watches(session)
            watches_data = [w.model_dump(mode="json") for w in watches]
            q_rows = (await session.execute(select(Query).order_by(Query.created_at.desc()).limit(8))).scalars().all()
            recent_queries = [{"id": str(q.id), "raw_text": q.raw_text} for q in q_rows]
    except Exception as exc:
        logger.debug("ui_initial_context_skipped", error=str(exc))

    return container.templates.TemplateResponse(
        request,
        "index.html",
        {
            "cost": cost,
            "watches": watches_data,
            "recent_queries": recent_queries,
            "max_papers_default": container.settings.max_papers,
            "has_gemini_key": bool(container.settings.gemini_api_key),
        },
    )


@router.post("/ui/search", response_class=HTMLResponse)
async def ui_start_search(
    request: Request,
    container: ContainerDep,
    query: Annotated[str, Form()],
    year_from: Annotated[str, Form()] = "",
    year_to: Annotated[str, Form()] = "",
    max_papers: Annotated[int, Form()] = 1000,
) -> Response:
    """HTMX handler starting or reusing a search query and rendering the live workspace panel."""
    cfg = container.settings
    clamped_max = max(1, min(int(max_papers), cfg.max_papers, 10_000))
    yf = int(year_from) if year_from.strip().isdigit() else None
    yt = int(year_to) if year_to.strip().isdigit() else None
    filters = QueryFilters(year_from=yf, year_to=yt)

    factory = container.get_session_factory()
    async with factory() as session:
        query_row, plan, reused = await get_or_create_planned_query(
            session,
            query,
            filters=filters,
            max_papers=clamped_max,
            llm_client=container.get_llm_client(),
            settings=cfg,
        )
        if reused and plan.max_papers != clamped_max:
            plan.max_papers = clamped_max
            query_row.plan = plan.model_dump(mode="json")
        cov: CoverageCheckResult = await check_local_coverage(
            session,
            query_row,
            container.get_embedder(),
            settings=cfg,
        )
        query_id = query_row.id
        await session.commit()

    if not (cov.cache_hit and cov.latest_version_num is not None):
        container.task_runner.enqueue_crawl(
            session_factory=factory,
            query_id=query_id,
            adapters=container.get_adapters(),
            embedder=container.get_embedder(),
            reranker=container.get_reranker(),
            settings=cfg,
        )

    return await ui_workspace_fragment(request=request, query_id=query_id, container=container)


@router.get("/ui/workspace/{query_id}", response_class=HTMLResponse)
async def ui_workspace_fragment(
    request: Request,
    query_id: UUID,
    container: ContainerDep,
) -> Response:
    """HTMX polling/refresh fragment rendering live crawl progress, stats, topic clusters, exports, and Q&A."""
    factory = container.get_session_factory()
    async with factory() as session:
        query_obj = await session.get(Query, query_id)
        if query_obj is None:
            raise NotFoundError(f"Query {query_id} not found")
        search_status = await build_search_status(session, container, query_id)

        papers: list[PaperOut] = []
        stats_data: dict[str, Any] = {}
        versions_list: list[DatasetVersion] = []

        if search_status.state == "ready" or search_status.paper_count > 0:
            try:
                papers = await get_version_papers(session, query_id)
            except NotFoundError:
                papers = await _load_live_in_dataset_papers(session, query_id)

            if search_status.state == "ready":
                stats_data = await compute_dataset_stats(session, query_id)

            versions_list = list(
                (
                    await session.execute(
                        select(DatasetVersion)
                        .where(DatasetVersion.query_id == query_id)
                        .order_by(DatasetVersion.version_num.desc())
                    )
                )
                .scalars()
                .all()
            )

        raw_text = query_obj.raw_text
        plan_dict = dict(query_obj.plan or {})

    return container.templates.TemplateResponse(
        request,
        "partials/workspace.html",
        {
            "query_id": str(query_id),
            "raw_query": raw_text,
            "plan": plan_dict,
            "status": search_status,
            "papers": papers[:30],
            "total_papers": len(papers) if papers else search_status.paper_count,
            "stats": stats_data,
            "versions": versions_list,
        },
    )


@router.post("/ui/queries/{query_id}/watch", response_class=HTMLResponse)
async def ui_watch_query(
    query_id: UUID,
    session: SessionDep,
    interval_hours: Annotated[int, Form()] = 168,
) -> HTMLResponse:
    """HTMX endpoint saving a weekly/periodic incremental watch on ``query_id``."""
    watch = await create_or_update_watch(session, query_id, interval_hours=max(1, interval_hours), enabled=True)
    await session.commit()
    return HTMLResponse(
        f'<span class="badge badge-ready">Watching every {watch.interval_hours}h (Watch #{watch.id})</span>'
    )


@router.post("/ui/ask", response_class=HTMLResponse)
async def ui_ask_question(
    request: Request,
    session: SessionDep,
    container: ContainerDep,
    query_id: Annotated[UUID, Form()],
    question: Annotated[str, Form()],
    version: Annotated[str, Form()] = "",
) -> Response:
    """HTMX endpoint rendering grounded RAG answer + verified `[n]` citations."""
    ver_num = int(version) if version.strip().isdigit() else None
    try:
        ans = await answer_question(
            session,
            query_id,
            question,
            version_num=ver_num,
            llm_client=container.get_llm_client(),
            settings=container.settings,
        )
        await session.commit()
    except BudgetExceededError as exc:
        escaped_err = html.escape(str(exc))
        return HTMLResponse(
            f'<div class="alert alert-error"><strong>Budget Guardrail (S3):</strong> {escaped_err}</div>',
            status_code=status.HTTP_200_OK,
        )

    return container.templates.TemplateResponse(
        request,
        "partials/ask_result.html",
        {"ans": ans},
    )
