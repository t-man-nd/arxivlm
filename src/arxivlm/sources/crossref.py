"""Crossref /works search adapter with cursor pagination, JATS stripping, and earliest-date extraction."""

from __future__ import annotations

import calendar
import re
from datetime import date
from typing import Any

from arxivlm.core.errors import SourceError
from arxivlm.core.schemas import AuthorIn, Page, PaperIn, QueryPlan, RawPaper
from arxivlm.pipeline.normalize import normalize_doi, strip_jats_html
from arxivlm.sources.http import ScholarlyHttpClient

_ORCID_URL_PREFIX_RE = re.compile(r"^https?://orcid\.org/", flags=re.IGNORECASE)
_SELECT_FIELDS = (
    "DOI,title,abstract,author,container-title,short-container-title,"
    "published,published-print,published-online,issued,type,URL,is-referenced-by-count"
)
_DATE_FIELDS = ("published-print", "published-online", "published", "issued")


def _parse_date_parts(block: Any) -> date | None:
    if not isinstance(block, dict):
        return None
    outer = block.get("date-parts")
    if not isinstance(outer, list) or not outer:
        return None
    parts = outer[0]
    if not isinstance(parts, list) or not parts or parts[0] is None:
        return None
    try:
        year = int(parts[0])
        if not (1000 <= year <= 9999):
            return None
        month = int(parts[1]) if len(parts) >= 2 and parts[1] is not None else 1
        month = min(12, max(1, month))
        max_day = calendar.monthrange(year, month)[1]
        day = int(parts[2]) if len(parts) >= 3 and parts[2] is not None else 1
        day = min(max_day, max(1, day))
        return date(year, month, day)
    except (TypeError, ValueError):
        return None


def _first_string(val: Any) -> str | None:
    if isinstance(val, str):
        cleaned = strip_jats_html(val)
        return cleaned
    if isinstance(val, list):
        for elem in val:
            if isinstance(elem, str):
                cleaned = strip_jats_html(elem)
                if cleaned:
                    return cleaned
    return None


class CrossrefAdapter:
    """Official Crossref REST API adapter using polite-pool ``mailto`` and cursor paging."""

    name: str = "crossref"
    BASE_URL: str = "https://api.crossref.org/works"

    def __init__(
        self,
        http_client: ScholarlyHttpClient,
        mailto: str | None = None,
    ) -> None:
        self._http = http_client
        self._mailto = mailto.strip() if mailto and mailto.strip() else None

    async def search(
        self,
        plan: QueryPlan,
        cursor: str | None = None,
        limit: int = 100,
        since_date: date | None = None,
    ) -> Page[RawPaper]:
        """Fetch one cursor-paginated page of works from Crossref."""
        query_str = (plan.source_queries.get(self.name) or plan.semantic_query or plan.intent).strip()
        rows = max(1, min(limit, 1000))
        cursor_val = cursor if cursor else "*"

        filters: list[str] = []
        from_date: date | None = since_date
        if plan.filters.year_from is not None:
            yf_date = date(plan.filters.year_from, 1, 1)
            from_date = max(from_date, yf_date) if from_date is not None else yf_date
        if from_date is not None:
            filters.append(f"from-pub-date:{from_date.isoformat()}")
        if plan.filters.year_to is not None:
            filters.append(f"until-pub-date:{date(plan.filters.year_to, 12, 31).isoformat()}")

        params: dict[str, str | int] = {
            "query": query_str,
            "rows": rows,
            "cursor": cursor_val,
            "select": _SELECT_FIELDS,
        }
        if filters:
            params["filter"] = ",".join(filters)
        if self._mailto is not None:
            params["mailto"] = self._mailto

        response = await self._http.get(self.name, self.BASE_URL, params=params)
        try:
            payload = response.json()
        except ValueError as exc:
            raise SourceError(self.name, f"Invalid JSON from Crossref: {exc}") from exc

        msg_obj = payload.get("message") if isinstance(payload, dict) else None
        msg: dict[str, Any] = msg_obj if isinstance(msg_obj, dict) else {}
        items_obj = msg.get("items")
        raw_items: list[Any] = items_obj if isinstance(items_obj, list) else []

        total_estimated: int | None = None
        if msg.get("total-results") is not None:
            try:
                total_estimated = int(msg["total-results"])
            except (TypeError, ValueError):
                total_estimated = None

        items: list[RawPaper] = []
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            ext_id = normalize_doi(str(entry.get("DOI") or "")) or str(entry.get("DOI") or "")
            items.append(RawPaper(source=self.name, external_id=ext_id, payload=entry))

        raw_next_cursor = msg.get("next-cursor")
        next_cursor = str(raw_next_cursor) if items and isinstance(raw_next_cursor, str) and raw_next_cursor else None

        return Page(items=items, next_cursor=next_cursor, total_estimated=total_estimated)

    def to_paper(self, raw: RawPaper) -> PaperIn:
        """Convert a Crossref work item into a normalized PaperIn."""
        item = raw.payload
        doi = normalize_doi(str(item.get("DOI") or raw.external_id) if (item.get("DOI") or raw.external_id) else None)
        title = _first_string(item.get("title")) or ""
        abstract = strip_jats_html(str(item["abstract"]) if isinstance(item.get("abstract"), str) else None)
        venue = _first_string(item.get("container-title")) or _first_string(item.get("short-container-title"))

        candidate_dates = [
            parsed for field in _DATE_FIELDS if (parsed := _parse_date_parts(item.get(field))) is not None
        ]
        first_published = min(candidate_dates) if candidate_dates else None
        date_source = self.name if first_published is not None else None

        citation_count: int | None = None
        if item.get("is-referenced-by-count") is not None:
            try:
                citation_count = int(item["is-referenced-by-count"])
            except (TypeError, ValueError):
                citation_count = None

        authors: list[AuthorIn] = []
        raw_authors = item.get("author")
        if isinstance(raw_authors, list):
            for author_obj in raw_authors:
                if not isinstance(author_obj, dict):
                    continue
                given = str(author_obj.get("given") or "").strip()
                family = str(author_obj.get("family") or "").strip()
                org_name = str(author_obj.get("name") or "").strip()
                full_name = " ".join(f"{given} {family}".split()) if (given or family) else org_name
                if not full_name:
                    continue
                orcid_raw = author_obj.get("ORCID")
                orcid = (
                    _ORCID_URL_PREFIX_RE.sub("", orcid_raw.strip()).strip("/ ") or None
                    if isinstance(orcid_raw, str) and orcid_raw.strip()
                    else None
                )
                authors.append(AuthorIn(name=full_name, orcid=orcid))

        return PaperIn(
            title=title,
            abstract=abstract,
            first_published=first_published,
            date_source=date_source,
            authors=authors,
            doi=doi,
            venue=venue,
            citation_count=citation_count,
            source=self.name,
        )
