"""PubMed NCBI E-utilities two-step (esearch + batched efetch) XML adapter."""

from __future__ import annotations

import calendar
import re
import xml.etree.ElementTree as ET
from datetime import date
from typing import Any

from arxivlm.core.errors import SourceError
from arxivlm.core.schemas import AuthorIn, Page, PaperIn, QueryPlan, RawPaper
from arxivlm.pipeline.normalize import normalize_doi
from arxivlm.sources.http import ScholarlyHttpClient

_ORCID_URL_PREFIX_RE = re.compile(r"^https?://orcid\.org/", flags=re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def _el_text(element: ET.Element | None) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _parse_month(raw: str) -> int:
    cleaned = raw.strip().lower().rstrip(".")
    if cleaned.isdigit() and 1 <= int(cleaned) <= 12:
        return int(cleaned)
    return _MONTH_MAP.get(cleaned[:3], 1) if cleaned else 1


def _parse_pubmed_date_el(date_el: ET.Element | None) -> date | None:
    if date_el is None:
        return None
    year_str = _el_text(date_el.find("Year"))
    if year_str.isdigit():
        year = int(year_str)
        month = _parse_month(_el_text(date_el.find("Month")))
        day_str = _el_text(date_el.find("Day"))
        max_day = calendar.monthrange(year, month)[1]
        day = min(max_day, max(1, int(day_str))) if day_str.isdigit() else 1
        return date(year, month, day)

    medline_date = _el_text(date_el.find("MedlineDate"))
    match = _YEAR_RE.search(medline_date) if medline_date else None
    if match:
        month = next(
            (_MONTH_MAP[tok[:3]] for tok in re.split(r"[\s\-/,]+", medline_date.lower()) if tok[:3] in _MONTH_MAP),
            1,
        )
        return date(int(match.group(1)), month, 1)
    return None


def _parse_pubmed_article(article_el: ET.Element) -> dict[str, Any]:
    medline = article_el.find("MedlineCitation")
    pubmed_data = article_el.find("PubmedData")
    pmid = _el_text(medline.find("PMID")) if medline is not None else ""
    article = medline.find("Article") if medline is not None else None
    title = _el_text(article.find("ArticleTitle")) if article is not None else ""

    abstract_sections: list[str] = []
    for ab_el in article.findall("Abstract/AbstractText") if article is not None else []:
        sec_body = _el_text(ab_el)
        if not sec_body:
            continue
        label = (ab_el.attrib.get("Label") or "").strip()
        prefix = f"{label}: " if label and not sec_body.lower().startswith(label.lower()) else ""
        abstract_sections.append(f"{prefix}{sec_body}")
    abstract = "\n".join(abstract_sections) or None

    venue = (
        (_el_text(article.find("Journal/Title")) if article is not None else "")
        or (_el_text(medline.find("MedlineJournalInfo/MedlineTA")) if medline is not None else "")
        or None
    )

    doi_raw = next(
        (
            val
            for id_el in (pubmed_data.findall("ArticleIdList/ArticleId") if pubmed_data is not None else [])
            if (id_el.attrib.get("IdType") or "").lower() == "doi" and (val := _el_text(id_el))
        ),
        None,
    )
    if doi_raw is None and article is not None:
        doi_raw = next(
            (
                val
                for eloc in article.findall("ELocationID")
                if (eloc.attrib.get("EIdType") or "").lower() == "doi" and (val := _el_text(eloc))
            ),
            None,
        )

    candidate_dates: list[date] = []
    if article is not None:
        date_els = [article.find("Journal/JournalIssue/PubDate"), *article.findall("ArticleDate")]
        candidate_dates = [d for el in date_els if (d := _parse_pubmed_date_el(el)) is not None]
    if not candidate_dates and pubmed_data is not None:
        candidate_dates = [
            d
            for hist_el in pubmed_data.findall("History/PubMedPubDate")
            if (hist_el.attrib.get("PubStatus") or "").lower() in {"pubmed", "entrez", "medline"}
            and (d := _parse_pubmed_date_el(hist_el)) is not None
        ]
    first_published = min(candidate_dates).isoformat() if candidate_dates else None

    authors: list[dict[str, str | None]] = []
    for author_el in article.findall("AuthorList/Author") if article is not None else []:
        last_name = _el_text(author_el.find("LastName"))
        fore_name = _el_text(author_el.find("ForeName")) or _el_text(author_el.find("Initials"))
        full_name = f"{fore_name} {last_name}".strip() if last_name else _el_text(author_el.find("CollectiveName"))
        if not full_name:
            continue
        orcid = next(
            (
                _ORCID_URL_PREFIX_RE.sub("", raw_orcid).strip("/ ") or None
                for ident in author_el.findall("Identifier")
                if (ident.attrib.get("Source") or "").upper() == "ORCID" and (raw_orcid := _el_text(ident))
            ),
            None,
        )
        authors.append({"name": full_name, "orcid": orcid})

    return {
        "pmid": pmid,
        "title": title,
        "abstract": abstract,
        "venue": venue,
        "doi": doi_raw,
        "first_published": first_published,
        "authors": authors,
    }


class PubMedAdapter:
    """Official NCBI E-utilities PubMed adapter chaining ``esearch`` -> batched ``efetch`` (<= 200)."""

    name: str = "pubmed"
    ESEARCH_URL: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    EFETCH_URL: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    BATCH_SIZE: int = 200

    def __init__(self, http_client: ScholarlyHttpClient, api_key: str | None = None) -> None:
        self._http = http_client
        self._api_key = api_key.strip() if api_key and api_key.strip() else None

    async def search(
        self,
        plan: QueryPlan,
        cursor: str | None = None,
        limit: int = 100,
        since_date: date | None = None,
    ) -> Page[RawPaper]:
        """Run esearch to obtain PMIDs and batch-fetch full XML metadata via efetch."""
        try:
            retstart = max(0, int(cursor)) if cursor is not None else 0
        except ValueError as exc:
            raise SourceError(self.name, f"Invalid PubMed pagination cursor: {cursor!r}") from exc

        retmax = max(1, min(limit, 10000))
        term = (plan.source_queries.get(self.name) or plan.semantic_query or plan.intent).strip()

        esearch_params: dict[str, str | int] = {
            "db": "pubmed",
            "term": term,
            "retmode": "json",
            "retstart": retstart,
            "retmax": retmax,
            "usehistory": "y",
        }
        if self._api_key is not None:
            esearch_params["api_key"] = self._api_key

        from_date = since_date
        if plan.filters.year_from is not None:
            yf_date = date(plan.filters.year_from, 1, 1)
            from_date = max(from_date, yf_date) if from_date is not None else yf_date
        to_date = date(plan.filters.year_to, 12, 31) if plan.filters.year_to is not None else None

        if from_date is not None or to_date is not None:
            esearch_params["datetype"] = "pdat"
            esearch_params["mindate"] = (from_date or date(1800, 1, 1)).strftime("%Y/%m/%d")
            esearch_params["maxdate"] = (to_date or date(3000, 12, 31)).strftime("%Y/%m/%d")

        es_resp = await self._http.get(self.name, self.ESEARCH_URL, params=esearch_params)
        try:
            es_json = es_resp.json()
        except ValueError as exc:
            raise SourceError(self.name, f"Invalid JSON from PubMed esearch: {exc}") from exc

        es_obj = es_json.get("esearchresult") if isinstance(es_json, dict) else None
        es_res: dict[str, Any] = es_obj if isinstance(es_obj, dict) else {}
        count_str = str(es_res.get("count") or "")
        total_estimated = int(count_str) if count_str.isdigit() else None

        raw_idlist = es_res.get("idlist")
        id_list = [str(pid).strip() for pid in raw_idlist if str(pid).strip()] if isinstance(raw_idlist, list) else []
        if not id_list:
            return Page(items=[], next_cursor=None, total_estimated=total_estimated)

        items: list[RawPaper] = []
        for batch_start in range(0, len(id_list), self.BATCH_SIZE):
            batch_ids = id_list[batch_start : batch_start + self.BATCH_SIZE]
            efetch_params: dict[str, str] = {"db": "pubmed", "id": ",".join(batch_ids), "retmode": "xml"}
            if self._api_key is not None:
                efetch_params["api_key"] = self._api_key

            ef_resp = await self._http.get(self.name, self.EFETCH_URL, params=efetch_params)
            try:
                xml_root = ET.fromstring(ef_resp.content)
            except ET.ParseError as exc:
                raise SourceError(self.name, f"Invalid XML from PubMed efetch: {exc}") from exc

            for article_el in xml_root.findall(".//PubmedArticle"):
                parsed = _parse_pubmed_article(article_el)
                items.append(RawPaper(source=self.name, external_id=str(parsed.get("pmid") or ""), payload=parsed))

        next_offset = retstart + len(id_list)
        has_more = (total_estimated is not None and next_offset < total_estimated) or (
            total_estimated is None and len(id_list) >= retmax
        )
        return Page(items=items, next_cursor=str(next_offset) if has_more else None, total_estimated=total_estimated)

    def to_paper(self, raw: RawPaper) -> PaperIn:
        """Convert a parsed PubmedArticle payload into a normalized PaperIn."""
        data = raw.payload
        pmid = str(data.get("pmid") or raw.external_id or "").strip() or None
        title = " ".join(str(data.get("title") or "").split())
        abs_val = data.get("abstract")
        abstract = abs_val.strip() if isinstance(abs_val, str) and abs_val.strip() else None
        venue_val = data.get("venue")
        venue = " ".join(venue_val.split()) if isinstance(venue_val, str) and venue_val.strip() else None
        doi = normalize_doi(str(data["doi"]) if data.get("doi") is not None else None)

        fp_raw = data.get("first_published")
        first_published: date | None = None
        if isinstance(fp_raw, str) and len(fp_raw) >= 10:
            try:
                first_published = date.fromisoformat(fp_raw[:10])
            except ValueError:
                first_published = None

        authors: list[AuthorIn] = []
        authors_obj = data.get("authors")
        raw_authors: list[Any] = authors_obj if isinstance(authors_obj, list) else []
        for entry in raw_authors:
            if isinstance(entry, dict) and (name := " ".join(str(entry.get("name") or "").split())):
                orcid_val = entry.get("orcid")
                orcid = str(orcid_val).strip() or None if isinstance(orcid_val, str) else None
                authors.append(AuthorIn(name=name, orcid=orcid))

        return PaperIn(
            title=title,
            abstract=abstract,
            first_published=first_published,
            date_source=self.name if first_published is not None else None,
            authors=authors,
            doi=doi,
            pmid=pmid,
            venue=venue,
            source=self.name,
        )
