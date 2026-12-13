"""Semantic Scholar Graph API bulk search adapter."""

from __future__ import annotations

from datetime import date
from typing import Any

from arxivlm.core.errors import SourceError
from arxivlm.core.schemas import AuthorIn, Page, PaperIn, QueryPlan, RawPaper
from arxivlm.pipeline.normalize import normalize_doi, strip_arxiv_version
from arxivlm.sources.http import ScholarlyHttpClient

_BULK_FIELDS = "paperId,externalIds,title,abstract,authors,venue,publicationDate,year,citationCount,journal"


def _parse_s2_date(pub_date: Any, year: Any) -> date | None:
    if isinstance(pub_date, str) and len(pub_date.strip()) >= 10:
        try:
            return date.fromisoformat(pub_date.strip()[:10])
        except ValueError:
            pass
    if year is not None:
        try:
            year_int = int(year)
            if 1000 <= year_int <= 9999:
                return date(year_int, 1, 1)
        except (TypeError, ValueError):
            pass
    return None


class SemanticScholarAdapter:
    """Official Semantic Scholar ``/graph/v1/paper/search/bulk`` token-paginated adapter."""

    name: str = "semantic_scholar"
    BASE_URL: str = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"

    def __init__(
        self,
        http_client: ScholarlyHttpClient,
        api_key: str | None = None,
    ) -> None:
        self._http = http_client
        self._api_key = api_key.strip() if api_key and api_key.strip() else None

    async def search(
        self,
        plan: QueryPlan,
        cursor: str | None = None,
        limit: int = 100,
        since_date: date | None = None,
    ) -> Page[RawPaper]:
        """Fetch one token-paginated page from Semantic Scholar bulk paper search."""
        del limit  # S2 bulk search sizes pages server-side and paginates via opaque token
        query_str = (plan.source_queries.get(self.name) or plan.semantic_query or plan.intent).strip()

        params: dict[str, str] = {
            "query": query_str,
            "fields": _BULK_FIELDS,
        }

        from_date: date | None = since_date
        if plan.filters.year_from is not None:
            yf_date = date(plan.filters.year_from, 1, 1)
            from_date = max(from_date, yf_date) if from_date is not None else yf_date

        to_date: date | None = date(plan.filters.year_to, 12, 31) if plan.filters.year_to is not None else None
        if from_date is not None or to_date is not None:
            from_str = from_date.isoformat() if from_date is not None else ""
            to_str = to_date.isoformat() if to_date is not None else ""
            params["publicationDateOrYear"] = f"{from_str}:{to_str}"

        if cursor is not None and cursor.strip():
            params["token"] = cursor.strip()

        headers: dict[str, str] | None = {"x-api-key": self._api_key} if self._api_key is not None else None

        response = await self._http.get(self.name, self.BASE_URL, params=params, headers=headers)
        try:
            payload = response.json()
        except ValueError as exc:
            raise SourceError(self.name, f"Invalid JSON from Semantic Scholar: {exc}") from exc

        if not isinstance(payload, dict):
            raise SourceError(self.name, "Unexpected Semantic Scholar response payload")

        data_obj = payload.get("data")
        raw_data: list[Any] = data_obj if isinstance(data_obj, list) else []
        total_estimated: int | None = None
        if payload.get("total") is not None:
            try:
                total_estimated = int(payload["total"])
            except (TypeError, ValueError):
                total_estimated = None

        items: list[RawPaper] = []
        for entry in raw_data:
            if not isinstance(entry, dict):
                continue
            paper_id = str(entry.get("paperId") or "").strip()
            items.append(RawPaper(source=self.name, external_id=paper_id, payload=entry))

        raw_token = payload.get("token")
        next_cursor = str(raw_token) if items and isinstance(raw_token, str) and raw_token.strip() else None

        return Page(items=items, next_cursor=next_cursor, total_estimated=total_estimated)

    def to_paper(self, raw: RawPaper) -> PaperIn:
        """Convert a Semantic Scholar paper record into a normalized PaperIn."""
        item = raw.payload
        s2_id = str(item.get("paperId") or raw.external_id or "").strip() or None

        ext_raw = item.get("externalIds")
        ext: dict[str, Any] = ext_raw if isinstance(ext_raw, dict) else {}

        doi_val = ext.get("DOI") or ext.get("doi")
        doi = normalize_doi(str(doi_val) if doi_val is not None else None)

        arxiv_val = ext.get("ArXiv") or ext.get("arxiv")
        arxiv_id = strip_arxiv_version(str(arxiv_val) if arxiv_val is not None else None)

        pmid_val = ext.get("PubMed") or ext.get("pubmed") or ext.get("PMID")
        pmid = str(pmid_val).strip() or None if pmid_val is not None else None

        title = " ".join(str(item.get("title") or "").split())
        abs_raw = item.get("abstract")
        abstract = " ".join(abs_raw.split()) if isinstance(abs_raw, str) and abs_raw.strip() else None

        venue_str = str(item.get("venue") or "").strip()
        if not venue_str and isinstance(item.get("journal"), dict):
            venue_str = str(item["journal"].get("name") or "").strip()
        venue = " ".join(venue_str.split()) if venue_str else None

        first_published = _parse_s2_date(item.get("publicationDate"), item.get("year"))
        date_source = self.name if first_published is not None else None

        citation_count: int | None = None
        if item.get("citationCount") is not None:
            try:
                citation_count = int(item["citationCount"])
            except (TypeError, ValueError):
                citation_count = None

        authors: list[AuthorIn] = []
        raw_authors = item.get("authors")
        if isinstance(raw_authors, list):
            for author_obj in raw_authors:
                if not isinstance(author_obj, dict):
                    continue
                name_clean = " ".join(str(author_obj.get("name") or "").split())
                if name_clean:
                    authors.append(AuthorIn(name=name_clean))

        return PaperIn(
            title=title,
            abstract=abstract,
            first_published=first_published,
            date_source=date_source,
            authors=authors,
            doi=doi,
            arxiv_id=arxiv_id,
            pmid=pmid,
            s2_id=s2_id,
            venue=venue,
            citation_count=citation_count,
            source=self.name,
        )
