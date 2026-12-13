"""Query fingerprinting, Gemini Flash structured QueryPlan generation, and multilingual Vi->En fallback (M4)."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.config import Settings, get_settings
from arxivlm.core.errors import BudgetExceededError
from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import KeywordsPlan, QueryFilters, QueryPlan
from arxivlm.db.models import Query
from arxivlm.llm.client import LLMClient

logger = get_logger(__name__)

_CANONICAL_SOURCES: tuple[str, ...] = (
    "arxiv",
    "openalex",
    "crossref",
    "semantic_scholar",
    "pubmed",
)

_PLANNER_PROMPT_PATH = Path(__file__).resolve().parent.parent / "llm" / "prompts" / "planner.md"

_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    flags=re.IGNORECASE,
)
_PUNCT_CLEAN_RE = re.compile(r"[^\w\s\-/+.]", flags=re.UNICODE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE)

# Common Vietnamese tone/diacritic typos and unaccented scholarly forms -> canonical Vietnamese
_VI_TYPO_FIXES: tuple[tuple[str, str], ...] = (
    ("nghỉên cứu", "nghiên cứu"),
    ("nghiên cưu", "nghiên cứu"),
    ("nghiên cứ", "nghiên cứu"),
    ("nghien cuu", "nghiên cứu"),
    ("xu huong", "xu hướng"),
    ("tong quan", "tổng quan"),
    ("hoc may", "học máy"),
    ("hoc sau", "học sâu"),
    ("hoc tang cuong", "học tăng cường"),
    ("tri tue nhan tao", "trí tuệ nhân tạo"),
    ("mo hinh ngon ngu lon", "mô hình ngôn ngữ lớn"),
    ("truy xuat tang cuong sinh", "truy xuất tăng cường sinh"),
    ("xu ly ngon ngu tu nhien", "xử lý ngôn ngữ tự nhiên"),
    ("thi giac may tinh", "thị giác máy tính"),
    ("mang no-ron", "mạng nơ ron"),
    ("mang no ron", "mạng nơ ron"),
    ("mạng nơ-ron", "mạng nơ ron"),
    ("mạng neural", "mạng nơ ron"),
)

# Meta / intent phrases in Vietnamese -> (intent_override, english_modifier_tokens)
_VI_META_PHRASES: tuple[tuple[str, str | None, tuple[str, ...]], ...] = (
    ("xu hướng nghiên cứu", "survey", ("research", "trends", "survey")),
    ("tổng quan nghiên cứu", "survey", ("research", "survey", "review")),
    ("bài báo tổng quan", "survey", ("survey", "review")),
    ("xu hướng", "survey", ("trends", "survey")),
    ("tổng quan", "survey", ("survey", "review")),
    ("so sánh hiệu năng", "comparison", ("benchmark", "comparison")),
    ("đánh giá chuẩn", "benchmark", ("benchmark", "evaluation")),
    ("so sánh", "comparison", ("comparison",)),
    ("nghiên cứu", None, ("research",)),
    ("hiện nay", None, ("current",)),
    ("hiện tại", None, ("current",)),
    ("gần đây", None, ("recent",)),
    ("mới nhất", None, ("recent",)),
    ("ứng dụng", None, ("applications",)),
    ("phương pháp", None, ("methods",)),
)

# Comprehensive Vietnamese -> English scholarly glossary (sorted longest-first at runtime)
_VI_DOMAIN_GLOSSARY_RAW: tuple[tuple[str, str], ...] = (
    ("truy xuất tăng cường sinh", "retrieval augmented generation"),
    ("tạo sinh tăng cường truy xuất", "retrieval augmented generation"),
    ("mô hình ngôn ngữ lớn", "large language models"),
    ("mô hình ngôn ngữ thị giác", "vision language models"),
    ("mô hình nền tảng", "foundation models"),
    ("mô hình khuếch tán", "diffusion models"),
    ("mô hình sinh", "generative models"),
    ("xử lý ngôn ngữ tự nhiên", "natural language processing"),
    ("thị giác máy tính", "computer vision"),
    ("trí tuệ nhân tạo tạo sinh", "generative artificial intelligence"),
    ("trí tuệ nhân tạo", "artificial intelligence"),
    ("mạng nơ ron đồ thị", "graph neural networks"),
    ("mạng nơ ron tích chập", "convolutional neural networks"),
    ("mạng nơ ron hồi quy", "recurrent neural networks"),
    ("mạng đối nghịch sinh", "generative adversarial networks"),
    ("mạng nơ ron", "neural networks"),
    ("học tăng cường từ phản hồi con người", "reinforcement learning from human feedback"),
    ("học không giám sát", "unsupervised learning"),
    ("học tự giám sát", "self-supervised learning"),
    ("học bán giám sát", "semi-supervised learning"),
    ("học có giám sát", "supervised learning"),
    ("học chuyển giao", "transfer learning"),
    ("học liên kết", "federated learning"),
    ("học tăng cường", "reinforcement learning"),
    ("học biểu diễn", "representation learning"),
    ("học đa phương thức", "multimodal learning"),
    ("học sâu", "deep learning"),
    ("học máy", "machine learning"),
    ("khai phá dữ liệu", "data mining"),
    ("khoa học dữ liệu", "data science"),
    ("cơ sở dữ liệu vector", "vector databases"),
    ("tìm kiếm ngữ nghĩa", "semantic search"),
    ("truy xuất thông tin", "information retrieval"),
    ("hệ thống gợi ý", "recommender systems"),
    ("đồ thị tri thức", "knowledge graphs"),
    ("tinh chỉnh mô hình", "fine-tuning"),
    ("tinh chỉnh", "fine-tuning"),
    ("lượng tử hóa", "quantization"),
    ("chưng cất tri thức", "knowledge distillation"),
    ("cơ chế chú ý", "attention mechanism"),
    ("kiến trúc transformer", "transformer architecture"),
    ("nhận dạng giọng nói", "speech recognition"),
    ("dịch máy", "machine translation"),
    ("phân tích cảm xúc", "sentiment analysis"),
    ("hỏi đáp y tế", "medical question answering"),
    ("hỏi đáp", "question answering"),
    ("tóm tắt văn bản", "text summarization"),
    ("phân đoạn ảnh", "image segmentation"),
    ("phát hiện đối tượng", "object detection"),
    ("thị giác", "computer vision"),
    ("an ninh mạng", "cybersecurity"),
    ("bảo mật", "security"),
    ("quyền riêng tư", "privacy"),
    ("điện toán đám mây", "cloud computing"),
    ("điện toán lượng tử", "quantum computing"),
    ("tin sinh học", "bioinformatics"),
    ("y sinh học", "biomedical"),
    ("y sinh", "biomedical"),
    ("lâm sàng", "clinical"),
    ("chẩn đoán y khoa", "medical diagnosis"),
    ("khám phá thuốc", "drug discovery"),
    ("phát triển thuốc", "drug discovery"),
    ("ung thư", "cancer oncology"),
    ("di truyền học", "genomics"),
    ("vật lý lượng tử", "quantum physics"),
    ("toán tối ưu", "mathematical optimization"),
    ("tối ưu hóa", "optimization"),
)

_VI_DOMAIN_GLOSSARY: tuple[tuple[str, str], ...] = tuple(
    sorted(_VI_DOMAIN_GLOSSARY_RAW, key=lambda item: len(item[0]), reverse=True)
)

_VI_FILLER_PHRASES: tuple[str, ...] = (
    "như thế nào",
    "có những gì",
    "có những",
    "đối với",
    "bao nhiêu",
    "thế nào",
    "là gì",
    "ra sao",
)

_STOPWORDS_VI_EN = frozenset(
    {
        # Vietnamese function/question words
        "là",
        "gì",
        "cho",
        "về",
        "của",
        "và",
        "hoặc",
        "hay",
        "trong",
        "trên",
        "với",
        "các",
        "những",
        "một",
        "này",
        "đó",
        "nào",
        "được",
        "có",
        "không",
        "tại",
        "ở",
        "từ",
        "đến",
        "theo",
        "khi",
        "để",
        "bằng",
        # English function words
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "which",
        "with",
    }
)


def compute_query_fingerprint(
    raw_query: str,
    filters: QueryFilters | None = None,
) -> bytes:
    """Compute a deterministic 32-byte SHA-256 fingerprint over normalized query text and filters."""
    norm_query = " ".join(unicodedata.normalize("NFKC", raw_query).lower().split())
    eff_filters = filters if filters is not None else QueryFilters()
    norm_types = sorted({t.strip().lower() for t in eff_filters.types if t and t.strip()})
    canonical_payload = json.dumps(
        {
            "q": norm_query,
            "types": norm_types,
            "year_from": eff_filters.year_from,
            "year_to": eff_filters.year_to,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical_payload.encode("utf-8")).digest()


def _detect_language(text: str) -> str:
    lowered = unicodedata.normalize("NFKC", text).lower()
    if _VI_DIACRITIC_RE.search(lowered):
        return "vi"
    for typo_src, _ in _VI_TYPO_FIXES:
        if typo_src in lowered:
            return "vi"
    return "en"


def _replace_whole_phrase(text: str, phrase: str, replacement: str = " ") -> tuple[str, bool]:
    pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", flags=re.UNICODE)
    if not pattern.search(text):
        return text, False
    updated = pattern.sub(replacement, text)
    return " ".join(updated.split()), True


def _format_source_queries(
    core_phrases: list[str],
    modifier_tokens: list[str],
    *,
    intent: str,
) -> dict[str, str]:
    """Construct tailored boolean/keyword query strings for all 5 official scholarly APIs."""
    phrases = [p.strip() for p in core_phrases if p and p.strip()]
    if not phrases:
        phrases = ["scientific research"]

    def _quote_if_multi(term: str) -> str:
        return f'"{term}"' if " " in term else term

    arxiv_clauses = [f"all:{_quote_if_multi(p)}" for p in phrases]
    if intent == "survey" and len(phrases) == 1:
        arxiv_clauses.append("(all:survey OR all:review OR all:trends)")
    arxiv_query = " AND ".join(arxiv_clauses)

    pubmed_clauses = [f"{_quote_if_multi(p)}[Title/Abstract]" for p in phrases]
    if intent == "survey" and len(phrases) == 1:
        pubmed_clauses.append("(survey[Title/Abstract] OR review[Title/Abstract])")
    pubmed_query = " AND ".join(pubmed_clauses)

    s2_parts = [_quote_if_multi(p) for p in phrases]
    if intent == "survey" and len(phrases) == 1:
        s2_parts.append("survey")
    s2_query = " ".join(s2_parts)

    broad_keywords = " ".join([*phrases, *modifier_tokens]).strip() or " ".join(phrases)
    return {
        "arxiv": arxiv_query,
        "openalex": broad_keywords,
        "crossref": broad_keywords,
        "semantic_scholar": s2_query,
        "pubmed": pubmed_query,
    }


def build_fallback_plan(
    raw_query: str,
    filters: QueryFilters | None = None,
    max_papers: int = 10_000,
) -> QueryPlan:
    """Deterministically translate Vietnamese/English queries into a structured QueryPlan without an LLM."""
    clamped_max = max(1, min(int(max_papers), 10_000))
    eff_filters = filters.model_copy(deep=True) if filters is not None else QueryFilters()
    language = _detect_language(raw_query)

    working = unicodedata.normalize("NFKC", raw_query).lower()
    working = _PUNCT_CLEAN_RE.sub(" ", working)
    working = " ".join(working.split())

    for src_typo, fixed in _VI_TYPO_FIXES:
        working, _ = _replace_whole_phrase(working, src_typo, fixed)

    for filler in _VI_FILLER_PHRASES:
        working, _ = _replace_whole_phrase(working, filler, " ")

    intent = "search"
    modifier_tokens: list[str] = []
    seen_modifiers: set[str] = set()

    for meta_vi, meta_intent, meta_en_tokens in _VI_META_PHRASES:
        working, matched = _replace_whole_phrase(working, meta_vi, " ")
        if matched:
            if meta_intent is not None and intent == "search":
                intent = meta_intent
            for tok in meta_en_tokens:
                if tok not in seen_modifiers:
                    seen_modifiers.add(tok)
                    modifier_tokens.append(tok)

    # Order temporal modifiers ("current" / "recent") ahead of "research trends survey" for natural English
    temporal = [t for t in modifier_tokens if t in {"current", "recent"}]
    non_temporal = [t for t in modifier_tokens if t not in {"current", "recent"}]
    modifier_tokens = [*temporal, *non_temporal]

    core_phrases: list[str] = []
    seen_core: set[str] = set()
    for vi_phrase, en_phrase in _VI_DOMAIN_GLOSSARY:
        working, matched = _replace_whole_phrase(working, vi_phrase, " ")
        if matched and en_phrase not in seen_core:
            seen_core.add(en_phrase)
            core_phrases.append(en_phrase)

    residual_tokens = [
        tok.strip("-/.") for tok in working.split() if tok.strip("-/.") and tok.strip("-/.") not in _STOPWORDS_VI_EN
    ]

    if language == "en" and not core_phrases:
        cleaned_raw = " ".join(_PUNCT_CLEAN_RE.sub(" ", unicodedata.normalize("NFKC", raw_query)).split())
        if any(w in cleaned_raw.lower().split() for w in ("survey", "review", "trends", "overview")):
            intent = "survey"
        if residual_tokens:
            core_phrases = [" ".join(residual_tokens[:6])] if len(residual_tokens) <= 3 else residual_tokens[:5]
        semantic_query = cleaned_raw or "scientific research"
    else:
        if residual_tokens:
            residual_phrase = " ".join(residual_tokens)
            if residual_phrase not in seen_core:
                core_phrases.append(residual_phrase)
        sem_parts = [*core_phrases, *modifier_tokens]
        semantic_query = " ".join(sem_parts).strip() or "scientific research"

    if not core_phrases:
        core_phrases = [semantic_query]

    keywords = KeywordsPlan(
        must=list(core_phrases[:4]),
        should=list(dict.fromkeys([*core_phrases[4:], *modifier_tokens])),
        exclude=[],
    )
    source_queries = _format_source_queries(core_phrases, modifier_tokens, intent=intent)

    return QueryPlan(
        intent=intent,
        language=language,
        semantic_query=semantic_query,
        keywords=keywords,
        source_queries=source_queries,
        filters=eff_filters,
        max_papers=clamped_max,
    )


def _load_planner_prompt() -> str:
    return _PLANNER_PROMPT_PATH.read_text(encoding="utf-8").strip()


def _extract_response_content(response: Any) -> str:
    choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
    if not choices:
        return ""
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else getattr(first, "message", None)
    if message is None:
        return ""
    content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
    if not isinstance(content, str):
        return ""
    stripped = content.strip()
    return _CODE_FENCE_RE.sub("", stripped).strip()


async def build_query_plan(
    raw_query: str,
    filters: QueryFilters | None = None,
    max_papers: int = 10_000,
    *,
    llm_client: LLMClient | None = None,
    session: AsyncSession | None = None,
    query_id: UUID | None = None,
    settings: Settings | None = None,
) -> QueryPlan:
    """Generate a validated QueryPlan via Gemini Flash structured output with deterministic fallback."""
    cfg = settings if settings is not None else (llm_client.settings if llm_client is not None else get_settings())
    clamped_max = max(1, min(int(max_papers), cfg.max_papers, 10_000))
    eff_filters = filters.model_copy(deep=True) if filters is not None else QueryFilters()

    model_name = cfg.llm_planner_model
    if model_name.lower().startswith("gemini") and not (cfg.gemini_api_key and cfg.gemini_api_key.strip()):
        logger.info(
            "planner_missing_api_key_fallback",
            query_id=str(query_id) if query_id else None,
            model=model_name,
        )
        return build_fallback_plan(raw_query, filters=eff_filters, max_papers=clamped_max)

    active_client = llm_client if llm_client is not None else LLMClient(settings=cfg)
    system_prompt = _load_planner_prompt()
    user_payload = json.dumps(
        {
            "query": raw_query.strip(),
            "filters": eff_filters.model_dump(mode="json"),
            "max_papers": clamped_max,
        },
        ensure_ascii=False,
    )

    try:
        response = await active_client.complete(
            session,
            operation="plan",
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
            query_id=query_id,
            response_format=QueryPlan,
            temperature=0.0,
        )
    except BudgetExceededError:
        if cfg.planner_fallback_on_budget:
            logger.warning(
                "planner_budget_exceeded_fallback",
                query_id=str(query_id) if query_id else None,
                model=model_name,
            )
            return build_fallback_plan(raw_query, filters=eff_filters, max_papers=clamped_max)
        raise
    except Exception as exc:
        logger.warning(
            "planner_llm_error_fallback",
            query_id=str(query_id) if query_id else None,
            model=model_name,
            error=str(exc),
        )
        return build_fallback_plan(raw_query, filters=eff_filters, max_papers=clamped_max)

    raw_content = _extract_response_content(response)
    if not raw_content:
        logger.warning("planner_empty_response_fallback", query_id=str(query_id) if query_id else None)
        return build_fallback_plan(raw_query, filters=eff_filters, max_papers=clamped_max)

    try:
        plan = QueryPlan.model_validate_json(raw_content)
    except (ValidationError, ValueError) as exc:
        logger.warning(
            "planner_invalid_json_fallback",
            query_id=str(query_id) if query_id else None,
            error=str(exc),
        )
        return build_fallback_plan(raw_query, filters=eff_filters, max_papers=clamped_max)

    # Enforce D3 cap, explicit user filter bounds, and complete 5-source coverage
    plan.max_papers = max(1, min(plan.max_papers, clamped_max, 10_000))
    if filters is not None:
        if filters.year_from is not None:
            plan.filters.year_from = filters.year_from
        if filters.year_to is not None:
            plan.filters.year_to = filters.year_to
        if filters.types:
            plan.filters.types = list(filters.types)

    if not plan.semantic_query.strip():
        fallback = build_fallback_plan(raw_query, filters=plan.filters, max_papers=plan.max_papers)
        plan.semantic_query = fallback.semantic_query

    missing_sources = [s for s in _CANONICAL_SOURCES if not plan.source_queries.get(s, "").strip()]
    if missing_sources:
        fallback = build_fallback_plan(plan.semantic_query, filters=plan.filters, max_papers=plan.max_papers)
        for src in missing_sources:
            plan.source_queries[src] = fallback.source_queries[src]

    return plan


async def get_or_create_planned_query(
    session: AsyncSession,
    raw_query: str,
    *,
    filters: QueryFilters | None = None,
    max_papers: int = 10_000,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
) -> tuple[Query, QueryPlan, bool]:
    """Lookup an existing Query by SHA-256 fingerprint or plan and persist a new Query row.

    Returns ``(query_row, query_plan, reused_existing)``.
    """
    cfg = settings if settings is not None else get_settings()
    clamped_max = max(1, min(int(max_papers), cfg.max_papers, 10_000))
    eff_filters = filters.model_copy(deep=True) if filters is not None else QueryFilters()
    fp = compute_query_fingerprint(raw_query, eff_filters)

    existing = (await session.execute(select(Query).where(Query.fingerprint == fp))).scalar_one_or_none()
    if existing is not None:
        try:
            cached_plan = QueryPlan.model_validate(existing.plan)
            return existing, cached_plan, True
        except ValidationError:
            pass

    if existing is None:
        new_qid = uuid4()
        placeholder_plan = build_fallback_plan(raw_query, filters=eff_filters, max_papers=clamped_max)
        query_row = Query(
            id=new_qid,
            raw_text=raw_query.strip(),
            fingerprint=fp,
            plan=placeholder_plan.model_dump(mode="json"),
        )
        session.add(query_row)
        await session.flush()
    else:
        query_row = existing

    plan = await build_query_plan(
        raw_query,
        filters=eff_filters,
        max_papers=clamped_max,
        llm_client=llm_client,
        session=session,
        query_id=query_row.id,
        settings=cfg,
    )
    query_row.plan = plan.model_dump(mode="json")
    await session.flush()
    return query_row, plan, False


plan_query = get_or_create_planned_query
