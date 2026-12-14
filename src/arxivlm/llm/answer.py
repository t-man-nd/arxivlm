"""Grounded Gemini Pro RAG answering with context caching, SQL tool-calling, and keyless synthesis fallback (M5)."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.config import Settings, get_settings
from arxivlm.core.errors import BudgetExceededError
from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import PaperOut
from arxivlm.export.versioning import get_version_papers
from arxivlm.llm.client import LLMClient
from arxivlm.llm.tools import (
    compute_dataset_stats,
    execute_stats_tool,
    get_stats_tool_definitions,
)

logger = get_logger(__name__)

_ANSWER_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "answer.md"
_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    flags=re.IGNORECASE,
)
_VI_HINT_PHRASES: tuple[str, ...] = (
    "bao nhieu",
    "xu huong",
    "nghien cuu",
    "hoc may",
    "hoc sau",
    "thong ke",
    "bai bao",
    "theo nam",
    "tung nam",
    "tac gia",
)


class AnswerResponse(BaseModel):
    """Grounded RAG answer payload with verified dataset citations and SQL stats metadata."""

    query_id: UUID
    version_num: int | None = None
    question: str
    answer: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    stats_used: dict[str, Any] = Field(default_factory=dict)
    model: str
    used_fallback: bool = False


def _detect_question_language(question: str) -> str:
    norm = unicodedata.normalize("NFKC", question).lower()
    if _VI_DIACRITIC_RE.search(norm):
        return "vi"
    if any(phrase in norm for phrase in _VI_HINT_PHRASES):
        return "vi"
    return "en"


def _load_answer_prompt() -> str:
    return _ANSWER_PROMPT_PATH.read_text(encoding="utf-8").strip()


def build_rag_context(
    papers: Sequence[PaperOut],
    top_k: int = 150,
) -> tuple[str, dict[int, PaperOut]]:
    """Sort dataset papers by ``rerank_score`` then ``rank``, formatting top-K as numbered `[1]..[K]` blocks."""
    safe_k = max(1, int(top_k))
    ordered = sorted(
        papers,
        key=lambda p: (
            0 if p.rerank_score is not None else 1,
            -(p.rerank_score if p.rerank_score is not None else 0.0),
            p.rank if p.rank is not None else 1_000_000_000,
            -(p.rrf_score if p.rrf_score is not None else 0.0),
            str(p.id),
        ),
    )[:safe_k]

    citation_map: dict[int, PaperOut] = {}
    blocks: list[str] = []

    for idx, paper in enumerate(ordered, start=1):
        citation_map[idx] = paper
        year_str = str(paper.first_published.year) if paper.first_published is not None else "n.d."
        venue_str = paper.venue or "Unknown Venue"
        id_parts: list[str] = []
        if paper.doi:
            id_parts.append(f"DOI: {paper.doi}")
        if paper.arxiv_id:
            id_parts.append(f"arXiv: {paper.arxiv_id}")
        if paper.pmid:
            id_parts.append(f"PMID: {paper.pmid}")
        ids_label = ", ".join(id_parts) if id_parts else f"ID: {paper.id}"
        authors_str = ", ".join(paper.authors[:6]) if paper.authors else "Unknown Authors"
        if len(paper.authors) > 6:
            authors_str += " et al."
        cites_str = f" | Citations: {paper.citation_count}" if paper.citation_count is not None else ""
        abstract_str = (paper.abstract or "No abstract available.").strip()
        if len(abstract_str) > 1800:
            abstract_str = abstract_str[:1800].rstrip() + "..."

        blocks.append(
            f"[{idx}] {paper.title} — {venue_str}, {year_str}, {ids_label}{cites_str}\n"
            f"Authors: {authors_str}\n"
            f"Abstract: {abstract_str}"
        )

    return "\n\n".join(blocks), citation_map


def extract_valid_citations(
    answer_text: str,
    citation_map: Mapping[int, PaperOut],
) -> list[dict[str, Any]]:
    """Extract in-range `[n]` citations in order of first appearance, discarding hallucinated indices."""
    seen: set[int] = set()
    valid: list[dict[str, Any]] = []

    for match in _CITATION_GROUP_RE.finditer(answer_text):
        raw_nums = match.group(1).split(",")
        for tok in raw_nums:
            tok_clean = tok.strip()
            if not tok_clean.isdigit():
                continue
            idx = int(tok_clean)
            if idx in citation_map and idx not in seen:
                seen.add(idx)
                paper = citation_map[idx]
                valid.append(
                    {
                        "index": idx,
                        "paper_id": str(paper.id),
                        "title": paper.title,
                        "doi": paper.doi,
                        "arxiv_id": paper.arxiv_id,
                        "venue": paper.venue,
                        "year": paper.first_published.year if paper.first_published is not None else None,
                    }
                )

    return valid


def _strip_invalid_citation_markers(
    answer_text: str,
    citation_map: Mapping[int, PaperOut],
) -> str:
    """Rewrite `[n]` groups so out-of-range hallucinated citation indices are removed cleanly."""

    def _replace(match: re.Match[str]) -> str:
        kept: list[str] = []
        for tok in match.group(1).split(","):
            tok_clean = tok.strip()
            if tok_clean.isdigit() and int(tok_clean) in citation_map:
                kept.append(tok_clean)
        if not kept:
            return ""
        return "[" + ", ".join(kept) + "]"

    cleaned = _CITATION_GROUP_RE.sub(_replace, answer_text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([,.;:!?])", r"\1", cleaned)
    return cleaned.strip()


def _synthesize_keyless_fallback_answer(
    *,
    question: str,
    citation_map: Mapping[int, PaperOut],
    stats: Mapping[str, Any],
) -> str:
    """Build a rich grounded analytical summary (Vi/En) from verified SQL stats, clusters, and top papers."""
    lang = _detect_question_language(question)
    total_papers = int(stats.get("total_papers") or len(citation_map))
    by_year = list(stats.get("by_year") or [])
    top_venues = list(stats.get("top_venues") or [])
    top_authors = list(stats.get("top_authors") or [])
    sources = list(stats.get("sources") or [])
    clusters = list(stats.get("topic_clusters") or [])
    top_indices = sorted(citation_map.keys())[: min(5, len(citation_map))]

    if not citation_map:
        if lang == "vi":
            return (
                "[Chế độ tổng hợp cục bộ — chưa cấu hình GEMINI_API_KEY]\n"
                "Tập dữ liệu hiện tại có 0 bài báo nên chưa đủ thông tin thống kê để trả lời câu hỏi."
            )
        return (
            "[Deterministic Offline Synthesis Fallback — GEMINI_API_KEY not configured]\n"
            "The current dataset contains 0 papers, so there is insufficient evidence to answer this question."
        )

    if lang == "vi":
        lines: list[str] = [
            (
                f"**[Tổng hợp phân tích từ dữ liệu & thống kê SQL — chế độ fallback khi thiếu `GEMINI_API_KEY`]**\n"
                f"Dựa trên tập dữ liệu đã kiểm chứng gồm **{total_papers} bài báo khoa học**, dưới đây là kết quả "
                f'thống kê và tổng hợp học thuật cho câu hỏi: *"{question.strip()}"*'
            )
        ]

        if by_year:
            yr_parts = [f"năm **{row['year']}**: {row['count']} bài" for row in by_year if "year" in row]
            if yr_parts:
                lines.append("- **Phân bố số bài theo từng năm (SQL):** " + "; ".join(yr_parts) + ".")

        if top_venues:
            venue_parts = [f"{row['venue']} ({row['count']} bài)" for row in top_venues[:5] if row.get("venue")]
            if venue_parts:
                lines.append("- **Hội nghị / tạp chí tiêu biểu:** " + ", ".join(venue_parts) + ".")

        if top_authors:
            author_parts = [f"{row['author']} ({row['count']} bài)" for row in top_authors[:5] if row.get("author")]
            if author_parts:
                lines.append("- **Tác giả nổi bật trong tập dữ liệu:** " + ", ".join(author_parts) + ".")

        if sources:
            src_parts = [f"{row['source']} ({row['count']})" for row in sources if row.get("source")]
            if src_parts:
                lines.append("- **Độ phủ nguồn dữ liệu:** " + ", ".join(src_parts) + ".")

        if clusters:
            cluster_summaries: list[str] = []
            for cl in clusters[:4]:
                cid = int(cl.get("cluster_id", 0)) + 1
                size = cl.get("size", 0)
                share = cl.get("share_pct", 0.0)
                recent = cl.get("recent_share_pct", 0.0)
                reps = cl.get("representative_papers") or []
                rep_title = reps[0].get("title", "") if reps else ""
                rep_note = f" — đại diện: *{rep_title}*" if rep_title else ""
                cluster_summaries.append(
                    f"Cụm #{cid} ({size} bài, {share}% tập dữ liệu, tỉ trọng gần đây {recent}%{rep_note})"
                )
            lines.append(
                "- **Phân cụm chủ đề nghiên cứu (k-means trên embedding):** " + "; ".join(cluster_summaries) + "."
            )

        paper_notes: list[str] = []
        for idx in top_indices:
            p = citation_map[idx]
            yr = p.first_published.year if p.first_published else "n.d."
            ven = p.venue or "Preprint"
            snippet = (p.abstract or "").strip()
            if len(snippet) > 180:
                snippet = snippet[:180].rstrip() + "..."
            doi_note = f", DOI: {p.doi}" if p.doi else ""
            paper_notes.append(f"  - [{idx}] **{p.title}** ({ven}, {yr}{doi_note}): {snippet}")

        lines.append("**Các công trình tiêu biểu có căn cứ trực tiếp trong tập dữ liệu:**\n" + "\n".join(paper_notes))
        return "\n\n".join(lines)

    # English synthesis
    en_lines: list[str] = [
        (
            f"**[Deterministic Grounded Synthesis Fallback — `GEMINI_API_KEY` not configured]**\n"
            f"Based on verified SQL statistics, embedding topic clusters, and ranked papers across this "
            f'**{total_papers}-paper dataset**, here is the grounded analysis for: *"{question.strip()}"*'
        )
    ]

    if by_year:
        yr_parts_en = [f"**{row['year']}**: {row['count']} papers" for row in by_year if "year" in row]
        if yr_parts_en:
            en_lines.append("- **Publication trend by year (SQL):** " + "; ".join(yr_parts_en) + ".")

    if top_venues:
        venue_parts_en = [f"{row['venue']} ({row['count']} papers)" for row in top_venues[:5] if row.get("venue")]
        if venue_parts_en:
            en_lines.append("- **Leading venues:** " + ", ".join(venue_parts_en) + ".")

    if top_authors:
        author_parts_en = [f"{row['author']} ({row['count']} papers)" for row in top_authors[:5] if row.get("author")]
        if author_parts_en:
            en_lines.append("- **Top contributing authors:** " + ", ".join(author_parts_en) + ".")

    if sources:
        src_parts_en = [f"{row['source']} ({row['count']})" for row in sources if row.get("source")]
        if src_parts_en:
            en_lines.append("- **Source distribution:** " + ", ".join(src_parts_en) + ".")

    if clusters:
        cl_parts_en: list[str] = []
        for cl in clusters[:4]:
            cid = int(cl.get("cluster_id", 0)) + 1
            size = cl.get("size", 0)
            share = cl.get("share_pct", 0.0)
            recent = cl.get("recent_share_pct", 0.0)
            reps = cl.get("representative_papers") or []
            rep_title = reps[0].get("title", "") if reps else ""
            rep_note = f" — e.g. *{rep_title}*" if rep_title else ""
            cl_parts_en.append(f"Cluster #{cid} ({size} papers, {share}% share, {recent}% recent{rep_note})")
        en_lines.append("- **Embedding topic clusters (numpy k-means):** " + "; ".join(cl_parts_en) + ".")

    en_paper_notes: list[str] = []
    for idx in top_indices:
        p = citation_map[idx]
        yr = p.first_published.year if p.first_published else "n.d."
        ven = p.venue or "Preprint"
        snippet = (p.abstract or "").strip()
        if len(snippet) > 180:
            snippet = snippet[:180].rstrip() + "..."
        doi_note = f", DOI: {p.doi}" if p.doi else ""
        en_paper_notes.append(f"  - [{idx}] **{p.title}** ({ven}, {yr}{doi_note}): {snippet}")

    en_lines.append("**Key cited papers from the ranked dataset:**\n" + "\n".join(en_paper_notes))
    return "\n\n".join(en_lines)


def _extract_choice_message(response: Any) -> Any:
    choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
    if not choices:
        return None
    first = choices[0]
    return first.get("message") if isinstance(first, dict) else getattr(first, "message", None)


def _msg_field(msg: Any, key: str) -> Any:
    if msg is None:
        return None
    if isinstance(msg, dict):
        return msg.get(key)
    return getattr(msg, key, None)


async def answer_question(
    session: AsyncSession,
    query_id: UUID,
    question: str,
    version_num: int | None = None,
    *,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    max_tool_rounds: int = 4,
) -> AnswerResponse:
    """Answer a research question over a query's dataset using Gemini Pro RAG + SQL tools + context caching."""
    cfg = settings if settings is not None else (llm_client.settings if llm_client is not None else get_settings())
    papers = await get_version_papers(session, query_id, version_num)
    base_stats = await compute_dataset_stats(session, query_id, version_num=version_num)
    context_text, citation_map = build_rag_context(papers, top_k=cfg.rag_top_k)

    model_name = cfg.llm_answer_model
    is_default_client = llm_client is None or isinstance(llm_client, LLMClient)
    missing_gemini_key = model_name.lower().startswith("gemini") and not (
        cfg.gemini_api_key and cfg.gemini_api_key.strip()
    )

    if missing_gemini_key and is_default_client:
        logger.info(
            "answer_missing_api_key_fallback",
            query_id=str(query_id),
            version_num=version_num,
            model=model_name,
        )
        fallback_text = _synthesize_keyless_fallback_answer(
            question=question,
            citation_map=citation_map,
            stats=base_stats,
        )
        fallback_citations = extract_valid_citations(fallback_text, citation_map)
        return AnswerResponse(
            query_id=query_id,
            version_num=version_num,
            question=question,
            answer=fallback_text,
            citations=fallback_citations,
            stats_used=dict(base_stats),
            model="deterministic-fallback",
            used_fallback=True,
        )

    active_client: Any = llm_client if llm_client is not None else LLMClient(settings=cfg)
    system_prompt = _load_answer_prompt()
    version_tag = str(version_num) if version_num is not None else "latest"

    cached_dataset_block = (
        f"{system_prompt}\n\n"
        f"=== DATASET CONTEXT (query_id={query_id}, version={version_tag}, top_k={len(citation_map)}) ===\n"
        f"Precomputed SQL & Topic Cluster Summary:\n"
        f"{json.dumps(base_stats, ensure_ascii=False, default=str)}\n\n"
        f"Numbered Papers [1]..[{len(citation_map)}]:\n"
        f"{context_text}"
    )

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": cached_dataset_block,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "user",
            "content": question.strip(),
        },
    ]

    tool_defs = get_stats_tool_definitions()
    tool_outputs_recorded: dict[str, Any] = {}
    final_content = ""
    safe_rounds = max(1, int(max_tool_rounds))

    for round_idx in range(safe_rounds + 1):
        allow_tools = round_idx < safe_rounds
        call_kwargs: dict[str, Any] = {"temperature": 0.1}
        if allow_tools:
            call_kwargs["tools"] = tool_defs
            call_kwargs["tool_choice"] = "auto"

        try:
            response = await active_client.complete(
                session,
                operation="ask",
                model=model_name,
                messages=messages,
                query_id=query_id,
                **call_kwargs,
            )
        except BudgetExceededError:
            raise

        msg = _extract_choice_message(response)
        raw_tool_calls = _msg_field(msg, "tool_calls")
        msg_content = _msg_field(msg, "content")

        if raw_tool_calls and allow_tools:
            serialized_calls: list[dict[str, Any]] = []
            parsed_calls: list[tuple[str, str, dict[str, Any]]] = []

            for idx, tc in enumerate(raw_tool_calls):
                tc_id = str(_msg_field(tc, "id") or f"call_{round_idx}_{idx}")
                fn_obj = _msg_field(tc, "function")
                fn_name = str(_msg_field(fn_obj, "name") or "")
                raw_args = _msg_field(fn_obj, "arguments")
                if isinstance(raw_args, str):
                    args_str = raw_args
                    try:
                        args_dict = json.loads(raw_args) if raw_args.strip() else {}
                    except ValueError:
                        args_dict = {}
                elif isinstance(raw_args, dict):
                    args_dict = raw_args
                    args_str = json.dumps(raw_args)
                else:
                    args_dict = {}
                    args_str = "{}"

                if not isinstance(args_dict, dict):
                    args_dict = {}

                serialized_calls.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": args_str,
                        },
                    }
                )
                parsed_calls.append((tc_id, fn_name, args_dict))

            messages.append(
                {
                    "role": "assistant",
                    "content": msg_content if isinstance(msg_content, str) else None,
                    "tool_calls": serialized_calls,
                }
            )

            for tc_id, fn_name, args_dict in parsed_calls:
                tool_res = await execute_stats_tool(
                    session,
                    query_id,
                    fn_name,
                    args_dict,
                    version_num=version_num,
                )
                tool_outputs_recorded[fn_name] = tool_res
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": json.dumps(tool_res, ensure_ascii=False, default=str),
                    }
                )
            continue

        if isinstance(msg_content, str):
            final_content = msg_content.strip()
        elif isinstance(msg_content, list):
            parts = [
                str(part.get("text", ""))
                for part in msg_content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            final_content = "\n".join(p for p in parts if p).strip()
        break

    citations = extract_valid_citations(final_content, citation_map)
    cleaned_answer = _strip_invalid_citation_markers(final_content, citation_map)

    stats_used = dict(base_stats)
    if tool_outputs_recorded:
        stats_used["tool_calls"] = tool_outputs_recorded

    return AnswerResponse(
        query_id=query_id,
        version_num=version_num,
        question=question,
        answer=cleaned_answer,
        citations=citations,
        stats_used=stats_used,
        model=model_name,
        used_fallback=False,
    )
