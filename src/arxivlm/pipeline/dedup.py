"""Multi-source paper deduplication and authoritative field-level merging."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from arxivlm.core.schemas import AuthorIn, PaperIn
from arxivlm.pipeline.normalize import (
    compute_title_hash,
    extract_first_author_surname,
    normalize_doi,
    normalize_title,
    strip_arxiv_version,
)

_PMID_PREFIX_RE = re.compile(
    r"^(?:https?://pubmed\.ncbi\.nlm\.nih\.gov/|pmid:\s*)",
    flags=re.IGNORECASE,
)
_OPENALEX_PREFIX_RE = re.compile(r"^https?://openalex\.org/", flags=re.IGNORECASE)

VENUE_AUTHORITY: dict[str, int] = {
    "crossref": 5,
    "openalex": 4,
    "semantic_scholar": 3,
    "pubmed": 2,
    "arxiv": 1,
}

ABSTRACT_TIEBREAK_PRIORITY: dict[str, int] = {
    "arxiv": 5,
    "pubmed": 4,
    "semantic_scholar": 3,
    "openalex": 2,
    "crossref": 1,
}

DATE_TIEBREAK_PRIORITY: dict[str, int] = {
    "arxiv": 5,
    "pubmed": 4,
    "crossref": 3,
    "openalex": 2,
    "semantic_scholar": 1,
}


def _normalize_pmid(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = _PMID_PREFIX_RE.sub("", raw.strip()).strip("/ ")
    return cleaned if cleaned else None


def _normalize_openalex_id(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = _OPENALEX_PREFIX_RE.sub("", raw.strip()).strip("/ ")
    return cleaned if cleaned else None


def _primary_source(source: str) -> str:
    if not source or source == "unknown":
        return "unknown"
    parts = [part.strip() for part in source.split(",") if part.strip() and part.strip() != "unknown"]
    if not parts:
        return "unknown"
    return max(parts, key=lambda s: VENUE_AUTHORITY.get(s, 0))


def _extract_sources(source: str) -> list[str]:
    if not source or source == "unknown":
        return []
    return [part.strip() for part in source.split(",") if part.strip() and part.strip() != "unknown"]


class _UnionFind:
    """Disjoint-set data structure for transitive multi-source record clustering."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, idx: int) -> int:
        root = idx
        while self._parent[root] != root:
            root = self._parent[root]
        curr = idx
        while curr != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


@dataclass(slots=True)
class _PreparedPaper:
    index: int
    paper: PaperIn
    primary_src: str
    doi: str | None
    arxiv_id: str | None
    pmid: str | None
    openalex_id: str | None
    s2_id: str | None
    norm_title: str
    title_hash: bytes
    first_surname: str
    year: int | None


def _merge_authors(records: Sequence[_PreparedPaper]) -> list[AuthorIn]:
    with_authors = [r for r in records if r.paper.authors]
    if not with_authors:
        return []

    orcid_by_surname: dict[str, str] = {}
    for rec in with_authors:
        for author in rec.paper.authors:
            if author.orcid:
                surname = extract_first_author_surname([author])
                if surname and surname not in orcid_by_surname:
                    orcid_by_surname[surname] = author.orcid

    best_rec = max(
        with_authors,
        key=lambda r: (
            len(r.paper.authors),
            sum(1 for a in r.paper.authors if a.orcid),
            VENUE_AUTHORITY.get(r.primary_src, 0),
        ),
    )

    merged_authors: list[AuthorIn] = []
    for author in best_rec.paper.authors:
        name_clean = author.name.strip()
        if not name_clean:
            continue
        orcid = author.orcid
        if orcid is None:
            surname = extract_first_author_surname([author])
            orcid = orcid_by_surname.get(surname)
        merged_authors.append(AuthorIn(name=name_clean, orcid=orcid))
    return merged_authors


def _merge_cluster(records: Sequence[_PreparedPaper]) -> PaperIn:
    # 1. Title: prefer authoritative source with non-empty title
    best_title_rec = max(
        records,
        key=lambda r: (
            1 if r.paper.title.strip() else 0,
            VENUE_AUTHORITY.get(r.primary_src, 0),
            len(r.paper.title.strip()),
        ),
    )
    title = best_title_rec.paper.title.strip() or records[0].paper.title

    # 2. first_published = min(dates), tracking date_source
    first_published: date | None = None
    date_source: str | None = None
    dated_records = [r for r in records if r.paper.first_published is not None]
    if dated_records:
        earliest_rec = min(
            dated_records,
            key=lambda r: (
                r.paper.first_published or date.max,
                -DATE_TIEBREAK_PRIORITY.get(r.paper.date_source or r.primary_src, 0),
            ),
        )
        first_published = earliest_rec.paper.first_published
        date_source = earliest_rec.paper.date_source or (
            earliest_rec.primary_src if earliest_rec.primary_src != "unknown" else None
        )

    # 3. abstract = longest non-empty abstract, preferring arxiv / pubmed on equal-length ties
    abstract: str | None = None
    abstract_candidates: list[tuple[int, int, str]] = []
    for rec in records:
        if rec.paper.abstract is not None:
            cleaned_abs = rec.paper.abstract.strip()
            if cleaned_abs:
                tie_prio = max(
                    (ABSTRACT_TIEBREAK_PRIORITY.get(s, 0) for s in _extract_sources(rec.paper.source)),
                    default=0,
                )
                abstract_candidates.append((len(cleaned_abs), tie_prio, cleaned_abs))
    if abstract_candidates:
        abstract = max(abstract_candidates, key=lambda item: (item[0], item[1]))[2]

    # 4. venue = crossref > openalex > semantic_scholar > pubmed > arxiv
    venue: str | None = None
    venue_candidates: list[tuple[int, int, str]] = []
    for rec in records:
        if rec.paper.venue is not None:
            cleaned_venue = rec.paper.venue.strip()
            if cleaned_venue:
                v_prio = VENUE_AUTHORITY.get(rec.primary_src, 0)
                venue_candidates.append((v_prio, len(cleaned_venue), cleaned_venue))
    if venue_candidates:
        venue = max(venue_candidates, key=lambda item: (item[0], item[1]))[2]

    # 5. citation_count = max known citation count
    citations = [r.paper.citation_count for r in records if r.paper.citation_count is not None]
    citation_count = max(citations) if citations else None

    # 6. Union of external identifiers
    doi = next(
        (r.doi for r in sorted(records, key=lambda x: -VENUE_AUTHORITY.get(x.primary_src, 0)) if r.doi is not None),
        None,
    )
    arxiv_id = next(
        (
            r.arxiv_id
            for r in sorted(records, key=lambda x: 0 if x.primary_src == "arxiv" else 1)
            if r.arxiv_id is not None
        ),
        None,
    )
    pmid = next(
        (r.pmid for r in sorted(records, key=lambda x: 0 if x.primary_src == "pubmed" else 1) if r.pmid is not None),
        None,
    )
    openalex_id = next(
        (
            r.openalex_id
            for r in sorted(records, key=lambda x: 0 if x.primary_src == "openalex" else 1)
            if r.openalex_id is not None
        ),
        None,
    )
    s2_id = next(
        (
            r.s2_id
            for r in sorted(records, key=lambda x: 0 if x.primary_src == "semantic_scholar" else 1)
            if r.s2_id is not None
        ),
        None,
    )

    # 7. Union of contributing sources
    unique_sources: list[str] = []
    seen_sources: set[str] = set()
    for rec in records:
        for src in _extract_sources(rec.paper.source):
            if src not in seen_sources:
                seen_sources.add(src)
                unique_sources.append(src)
    merged_source = ",".join(sorted(unique_sources)) if unique_sources else "unknown"

    return PaperIn(
        title=title,
        abstract=abstract,
        first_published=first_published,
        date_source=date_source,
        authors=_merge_authors(records),
        doi=doi,
        arxiv_id=arxiv_id,
        pmid=pmid,
        openalex_id=openalex_id,
        s2_id=s2_id,
        venue=venue,
        citation_count=citation_count,
        source=merged_source,
    )


def dedup_and_merge(papers: Sequence[PaperIn]) -> list[PaperIn]:
    """Deduplicate and merge papers across sources by DOI -> arXiv ID -> PMID -> (title_hash, surname, year+-1)."""
    if not papers:
        return []

    prepared: list[_PreparedPaper] = []
    for idx, paper in enumerate(papers):
        norm_t = normalize_title(paper.title)
        prepared.append(
            _PreparedPaper(
                index=idx,
                paper=paper,
                primary_src=_primary_source(paper.source),
                doi=normalize_doi(paper.doi),
                arxiv_id=strip_arxiv_version(paper.arxiv_id),
                pmid=_normalize_pmid(paper.pmid),
                openalex_id=_normalize_openalex_id(paper.openalex_id),
                s2_id=paper.s2_id.strip() if paper.s2_id and paper.s2_id.strip() else None,
                norm_title=norm_t,
                title_hash=compute_title_hash(paper.title),
                first_surname=extract_first_author_surname(paper.authors),
                year=paper.first_published.year if paper.first_published is not None else None,
            )
        )

    uf = _UnionFind(len(prepared))

    # Pass 1: DOI exact normalized match
    doi_index: dict[str, int] = {}
    for rec in prepared:
        if rec.doi is not None:
            prev = doi_index.get(rec.doi)
            if prev is not None:
                uf.union(prev, rec.index)
            else:
                doi_index[rec.doi] = rec.index

    # Pass 2: Versionless arXiv ID match
    arxiv_index: dict[str, int] = {}
    for rec in prepared:
        if rec.arxiv_id is not None:
            prev = arxiv_index.get(rec.arxiv_id)
            if prev is not None:
                uf.union(prev, rec.index)
            else:
                arxiv_index[rec.arxiv_id] = rec.index

    # Pass 3: PMID match
    pmid_index: dict[str, int] = {}
    for rec in prepared:
        if rec.pmid is not None:
            prev = pmid_index.get(rec.pmid)
            if prev is not None:
                uf.union(prev, rec.index)
            else:
                pmid_index[rec.pmid] = rec.index

    # Pass 4: Fuzzy fallback (title_hash, first_author_surname, year +- 1)
    fuzzy_buckets: dict[tuple[bytes, str], list[_PreparedPaper]] = defaultdict(list)
    for rec in prepared:
        if rec.norm_title and rec.first_surname and rec.year is not None:
            fuzzy_buckets[(rec.title_hash, rec.first_surname)].append(rec)

    for bucket in fuzzy_buckets.values():
        if len(bucket) < 2:
            continue
        for i in range(len(bucket)):
            year_i = bucket[i].year
            if year_i is None:
                continue
            for j in range(i + 1, len(bucket)):
                year_j = bucket[j].year
                if year_j is not None and abs(year_i - year_j) <= 1:
                    uf.union(bucket[i].index, bucket[j].index)

    clusters: dict[int, list[_PreparedPaper]] = defaultdict(list)
    cluster_order: list[int] = []
    for rec in prepared:
        root = uf.find(rec.index)
        if root not in clusters:
            cluster_order.append(root)
        clusters[root].append(rec)

    return [_merge_cluster(clusters[root]) for root in cluster_order]
