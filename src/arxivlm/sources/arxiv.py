"""arXiv Atom XML search adapter."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import date
from typing import Any

from arxivlm.core.errors import SourceError
from arxivlm.core.schemas import AuthorIn, Page, PaperIn, QueryPlan, RawPaper
from arxivlm.pipeline.normalize import normalize_doi, strip_arxiv_version
from arxivlm.sources.http import ScholarlyHttpClient

_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ARXIV_NS = "{http://arxiv.org/schemas/atom}"
_OPENSEARCH_NS = "{http://a9.com/-/spec/opensearch/1.1/}"


def _el_text(element: ET.Element | None) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _parse_iso_date(raw: Any) -> date | None:
    if not isinstance(raw, str) or len(raw.strip()) < 10:
        return None
    try:
        return date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def _fmt_term(term: str) -> str:
    t = term.strip()
    return f'all:"{t}"' if " " in t else f"all:{t}"


class ArxivAdapter:
    """Official arXiv API Atom adapter honoring v1 publication dates and submittedDate windows."""

    name: str = "arxiv"
    BASE_URL: str = "https://export.arxiv.org/api/query"

    def __init__(self, http_client: ScholarlyHttpClient) -> None:
        self._http = http_client

    def _build_search_query(self, plan: QueryPlan, since_date: date | None) -> str:
        explicit = plan.source_queries.get(self.name, "").strip()
        if explicit:
            base_query = explicit
        elif plan.keywords.must or plan.keywords.should:
            clauses = [_fmt_term(t) for t in plan.keywords.must if t.strip()]
            shoulds = [_fmt_term(t) for t in plan.keywords.should if t.strip()]
            if shoulds:
                clauses.append(f"({' OR '.join(shoulds)})")
            base_query = " AND ".join(clauses) or f"all:{plan.semantic_query.strip()}"
            for ex in (t for t in plan.keywords.exclude if t.strip()):
                base_query = f"({base_query}) ANDNOT {_fmt_term(ex)}"
        else:
            raw_text = (plan.semantic_query or plan.intent).strip()
            tokens = [tok.strip('",:;()[]') for tok in raw_text.split() if tok.strip('",:;()[]')]
            base_query = " AND ".join(f"all:{tok}" for tok in tokens) if tokens else "all:science"

        start_date = since_date
        if plan.filters.year_from is not None:
            yf_date = date(plan.filters.year_from, 1, 1)
            start_date = max(start_date, yf_date) if start_date is not None else yf_date
        end_date = date(plan.filters.year_to, 12, 31) if plan.filters.year_to is not None else None

        if (start_date is not None or end_date is not None) and "submittedDate:" not in base_query:
            from_ts = f"{start_date.strftime('%Y%m%d')}0000" if start_date is not None else "199101010000"
            to_ts = f"{end_date.strftime('%Y%m%d')}2359" if end_date is not None else "299912312359"
            return f"({base_query}) AND submittedDate:[{from_ts} TO {to_ts}]"
        return base_query

    async def search(
        self,
        plan: QueryPlan,
        cursor: str | None = None,
        limit: int = 100,
        since_date: date | None = None,
    ) -> Page[RawPaper]:
        """Fetch one page of Atom entries from arXiv."""
        try:
            start = max(0, int(cursor)) if cursor is not None else 0
        except ValueError as exc:
            raise SourceError(self.name, f"Invalid arXiv pagination cursor: {cursor!r}") from exc

        max_results = max(1, min(limit, 2000))
        params: dict[str, str | int] = {
            "search_query": self._build_search_query(plan, since_date),
            "start": start,
            "max_results": max_results,
            "sortBy": "relevance",
        }
        response = await self._http.get(self.name, self.BASE_URL, params=params)
        try:
            root = ET.fromstring(response.content)
        except ET.ParseError as exc:
            raise SourceError(self.name, f"Failed to parse arXiv Atom XML: {exc}") from exc

        total_text = _el_text(root.find(f"{_OPENSEARCH_NS}totalResults"))
        total_estimated = int(total_text) if total_text.isdigit() else None

        items: list[RawPaper] = []
        for entry in root.findall(f"{_ATOM_NS}entry"):
            raw_id = _el_text(entry.find(f"{_ATOM_NS}id"))
            if "api/errors" in raw_id:
                raise SourceError(self.name, f"arXiv API error: {_el_text(entry.find(f'{_ATOM_NS}summary')) or raw_id}")

            arxiv_id = strip_arxiv_version(raw_id)
            title = _el_text(entry.find(f"{_ATOM_NS}title"))
            if not title and not arxiv_id:
                continue

            authors = [
                name for a_el in entry.findall(f"{_ATOM_NS}author") if (name := _el_text(a_el.find(f"{_ATOM_NS}name")))
            ]
            doi_raw = _el_text(entry.find(f"{_ARXIV_NS}doi")) or next(
                (
                    href
                    for link_el in entry.findall(f"{_ATOM_NS}link")
                    if link_el.attrib.get("title") == "doi" and (href := (link_el.attrib.get("href") or "").strip())
                ),
                None,
            )

            payload: dict[str, Any] = {
                "id": raw_id,
                "arxiv_id": arxiv_id,
                "title": title,
                "summary": _el_text(entry.find(f"{_ATOM_NS}summary")) or None,
                "published": _el_text(entry.find(f"{_ATOM_NS}published")) or None,
                "updated": _el_text(entry.find(f"{_ATOM_NS}updated")) or None,
                "authors": authors,
                "doi": doi_raw,
                "journal_ref": _el_text(entry.find(f"{_ARXIV_NS}journal_ref")) or None,
            }
            items.append(RawPaper(source=self.name, external_id=arxiv_id or raw_id, payload=payload))

        next_offset = start + len(items)
        has_more = bool(items) and (
            (total_estimated is not None and next_offset < total_estimated)
            or (total_estimated is None and len(items) >= max_results)
        )
        return Page(
            items=items,
            next_cursor=str(next_offset) if has_more else None,
            total_estimated=total_estimated,
        )

    def to_paper(self, raw: RawPaper) -> PaperIn:
        """Convert a parsed arXiv entry payload into a normalized PaperIn."""
        data = raw.payload
        arxiv_id = strip_arxiv_version(str(data.get("arxiv_id") or data.get("id") or raw.external_id or ""))
        title = " ".join(str(data.get("title") or "").split())
        summary = data.get("summary")
        abstract = " ".join(summary.split()) if isinstance(summary, str) and summary.strip() else None
        first_published = _parse_iso_date(data.get("published"))
        authors_obj = data.get("authors")
        raw_authors: list[Any] = authors_obj if isinstance(authors_obj, list) else []
        authors = [
            AuthorIn(name=" ".join(name.split())) for name in raw_authors if isinstance(name, str) and name.strip()
        ]
        doi = normalize_doi(str(data["doi"]) if data.get("doi") is not None else None)
        jref = data.get("journal_ref")
        venue = " ".join(jref.split()) if isinstance(jref, str) and jref.strip() else None

        return PaperIn(
            title=title,
            abstract=abstract,
            first_published=first_published,
            date_source=self.name if first_published is not None else None,
            authors=authors,
            doi=doi,
            arxiv_id=arxiv_id,
            venue=venue,
            source=self.name,
        )
