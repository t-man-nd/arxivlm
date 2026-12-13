"""OpenAlex /works search adapter with cursor pagination and inverted-index abstract reconstruction."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from arxivlm.core.errors import SourceError
from arxivlm.core.schemas import AuthorIn, Page, PaperIn, QueryPlan, RawPaper
from arxivlm.pipeline.normalize import (
    normalize_doi,
    rebuild_inverted_index_abstract,
    strip_arxiv_version,
)
from arxivlm.sources.http import ScholarlyHttpClient

_OPENALEX_ID_PREFIX_RE = re.compile(r"^https?://openalex\.org/", flags=re.IGNORECASE)
_PMID_URL_PREFIX_RE = re.compile(r"^(?:https?://pubmed\.ncbi\.nlm\.nih\.gov/|pmid:\s*)", flags=re.IGNORECASE)
_ORCID_URL_PREFIX_RE = re.compile(r"^https?://orcid\.org/", flags=re.IGNORECASE)

_SELECT_FIELDS = (
    "id,doi,title,display_name,publication_year,publication_date,ids,"
    "primary_location,type,authorships,cited_by_count,abstract_inverted_index"
)


def _clean_openalex_id(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = _OPENALEX_ID_PREFIX_RE.sub("", raw.strip()).strip("/ ")
    return cleaned if cleaned else None


def _clean_pmid(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = _PMID_URL_PREFIX_RE.sub("", raw.strip()).strip("/ ")
    return cleaned if cleaned else None


def _clean_orcid(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = _ORCID_URL_PREFIX_RE.sub("", raw.strip()).strip("/ ")
    return cleaned if cleaned else None


def _parse_openalex_date(pub_date: Any, pub_year: Any) -> date | None:
    if isinstance(pub_date, str) and len(pub_date.strip()) >= 10:
        try:
            return date.fromisoformat(pub_date.strip()[:10])
        except ValueError:
            pass
    if pub_year is not None:
        try:
            year_int = int(pub_year)
            if 1000 <= year_int <= 9999:
                return date(year_int, 1, 1)
        except (TypeError, ValueError):
            pass
    return None


class OpenAlexAdapter:
    """Official OpenAlex works adapter using cursor pagination and polite-pool credentials."""

    name: str = "openalex"
    BASE_URL: str = "https://api.openalex.org/works"

    def __init__(
        self,
        http_client: ScholarlyHttpClient,
        mailto: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._http = http_client
        self._mailto = mailto.strip() if mailto and mailto.strip() else None
        self._api_key = api_key.strip() if api_key and api_key.strip() else None

    async def search(
        self,
        plan: QueryPlan,
        cursor: str | None = None,
        limit: int = 100,
        since_date: date | None = None,
    ) -> Page[RawPaper]:
        """Fetch one cursor-paginated page of works from OpenAlex."""
        query_str = (plan.source_queries.get(self.name) or plan.semantic_query or plan.intent).strip()
        per_page = max(1, min(limit, 200))
        cursor_val = cursor if cursor else "*"

        filters: list[str] = []
        from_date: date | None = since_date
        if plan.filters.year_from is not None:
            yf_date = date(plan.filters.year_from, 1, 1)
            from_date = max(from_date, yf_date) if from_date is not None else yf_date
        if from_date is not None:
            filters.append(f"from_publication_date:{from_date.isoformat()}")
        if plan.filters.year_to is not None:
            filters.append(f"to_publication_date:{date(plan.filters.year_to, 12, 31).isoformat()}")

        params: dict[str, str | int] = {
            "search": query_str,
            "per-page": per_page,
            "cursor": cursor_val,
            "select": _SELECT_FIELDS,
        }
        if filters:
            params["filter"] = ",".join(filters)
        if self._mailto is not None:
            params["mailto"] = self._mailto
        if self._api_key is not None:
            params["api_key"] = self._api_key

        response = await self._http.get(self.name, self.BASE_URL, params=params)
        try:
            payload = response.json()
        except ValueError as exc:
            raise SourceError(self.name, f"Invalid JSON from OpenAlex: {exc}") from exc

        if not isinstance(payload, dict):
            raise SourceError(self.name, "Unexpected OpenAlex response structure")

        meta_obj = payload.get("meta")
        meta: dict[str, Any] = meta_obj if isinstance(meta_obj, dict) else {}
        results_obj = payload.get("results")
        results: list[Any] = results_obj if isinstance(results_obj, list) else []

        total_estimated: int | None = None
        if meta.get("count") is not None:
            try:
                total_estimated = int(meta["count"])
            except (TypeError, ValueError):
                total_estimated = None

        items: list[RawPaper] = []
        for work in results:
            if not isinstance(work, dict):
                continue
            ext_id = _clean_openalex_id(str(work.get("id") or "")) or str(work.get("id") or "")
            items.append(RawPaper(source=self.name, external_id=ext_id, payload=work))

        raw_next_cursor = meta.get("next_cursor")
        next_cursor = str(raw_next_cursor) if items and isinstance(raw_next_cursor, str) and raw_next_cursor else None

        return Page(items=items, next_cursor=next_cursor, total_estimated=total_estimated)

    def to_paper(self, raw: RawPaper) -> PaperIn:
        """Convert an OpenAlex work JSON object into a normalized PaperIn."""
        work = raw.payload
        ids_block = work.get("ids")
        ids: dict[str, Any] = ids_block if isinstance(ids_block, dict) else {}

        openalex_id = _clean_openalex_id(str(work.get("id") or ids.get("openalex") or raw.external_id or ""))
        doi = normalize_doi(
            str(work.get("doi") or ids.get("doi")) if (work.get("doi") or ids.get("doi")) is not None else None
        )
        arxiv_id = strip_arxiv_version(str(ids["arxiv"]) if ids.get("arxiv") is not None else None)
        pmid = _clean_pmid(str(ids["pmid"]) if ids.get("pmid") is not None else None)

        raw_title = work.get("title") or work.get("display_name") or ""
        title = " ".join(str(raw_title).split())

        inv_idx = work.get("abstract_inverted_index")
        abstract = rebuild_inverted_index_abstract(inv_idx) if isinstance(inv_idx, dict) else None

        venue: str | None = None
        primary_loc = work.get("primary_location")
        if isinstance(primary_loc, dict):
            src_obj = primary_loc.get("source")
            if isinstance(src_obj, dict):
                disp = src_obj.get("display_name")
                if isinstance(disp, str) and disp.strip():
                    venue = " ".join(disp.split())

        first_published = _parse_openalex_date(
            work.get("publication_date"),
            work.get("publication_year"),
        )
        date_source = self.name if first_published is not None else None

        citation_count: int | None = None
        if work.get("cited_by_count") is not None:
            try:
                citation_count = int(work["cited_by_count"])
            except (TypeError, ValueError):
                citation_count = None

        authors: list[AuthorIn] = []
        authorships = work.get("authorships")
        if isinstance(authorships, list):
            for entry in authorships:
                if not isinstance(entry, dict):
                    continue
                author_obj = entry.get("author")
                author_dict = author_obj if isinstance(author_obj, dict) else {}
                name_raw = author_dict.get("display_name") or entry.get("raw_author_name") or ""
                name_clean = " ".join(str(name_raw).split())
                if not name_clean:
                    continue
                orcid_val = author_dict.get("orcid")
                orcid = _clean_orcid(str(orcid_val)) if isinstance(orcid_val, str) else None
                authors.append(AuthorIn(name=name_clean, orcid=orcid))

        return PaperIn(
            title=title,
            abstract=abstract,
            first_published=first_published,
            date_source=date_source,
            authors=authors,
            doi=doi,
            arxiv_id=arxiv_id,
            pmid=pmid,
            openalex_id=openalex_id,
            venue=venue,
            citation_count=citation_count,
            source=self.name,
        )
