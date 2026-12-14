"""Differential database paper upsert, author linking, and halfvec(384) embedding indexing."""

from __future__ import annotations

import asyncio
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from uuid import UUID, uuid4

from sqlalchemy import ColumnElement, delete, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import AuthorIn, PaperIn
from arxivlm.db.models import Author, Paper, PaperAuthor, QueryResult
from arxivlm.pipeline.dedup import (
    ABSTRACT_TIEBREAK_PRIORITY,
    DATE_TIEBREAK_PRIORITY,
    VENUE_AUTHORITY,
    _extract_sources,
    _normalize_openalex_id,
    _normalize_pmid,
    _primary_source,
    dedup_and_merge,
)
from arxivlm.pipeline.embed import Embedder, format_paper_text
from arxivlm.pipeline.normalize import (
    compute_content_hash,
    compute_title_hash,
    extract_first_author_surname,
    normalize_doi,
    normalize_title,
    strip_arxiv_version,
)

logger = get_logger(__name__)


def _normalize_author_name(raw_name: str) -> tuple[str, str]:
    """Return ``(name_norm, display_name)`` unifying ``Last, First`` and ``First Last`` forms."""
    display = " ".join(unicodedata.normalize("NFKC", raw_name).strip().split())
    if not display:
        return "", ""
    if "," in display:
        last, rest = display.split(",", 1)
        reordered = f"{rest.strip()} {last.strip()}".strip()
    else:
        reordered = display
    chars = [ch if unicodedata.category(ch)[0] in {"L", "N", "M"} else " " for ch in reordered.lower()]
    norm = " ".join("".join(chars).split())
    return (norm if norm else display.lower()), display


def _merge_into_existing_paper(
    db_paper: Paper,
    inc: PaperIn,
    *,
    inc_doi: str | None,
    inc_arxiv: str | None,
    inc_pmid: str | None,
    inc_openalex: str | None,
    inc_s2: str | None,
    existing_by_doi: dict[str, Paper],
    existing_by_arxiv: dict[str, Paper],
    existing_by_pmid: dict[str, Paper],
) -> bool:
    """Merge an incoming PaperIn into an existing ORM Paper; return True if re-embedding is required."""
    old_content_hash = bytes(db_paper.content_hash)
    cur_sources = list(db_paper.sources or [])
    inc_sources = _extract_sources(inc.source)

    cur_max_auth = max((VENUE_AUTHORITY.get(s, 0) for s in cur_sources), default=0)
    inc_max_auth = max((VENUE_AUTHORITY.get(s, 0) for s in inc_sources), default=0)

    # 1. Title
    inc_title = inc.title.strip()
    if inc_title and (not db_paper.title.strip() or inc_max_auth > cur_max_auth):
        db_paper.title = inc_title
        db_paper.title_hash = compute_title_hash(inc_title)

    # 2. first_published = min across sources
    inc_primary = _primary_source(inc.source)
    inc_date_src = inc.date_source or (inc_primary if inc_primary != "unknown" else None)
    if inc.first_published is not None:
        if db_paper.first_published is None or inc.first_published < db_paper.first_published:
            db_paper.first_published = inc.first_published
            db_paper.date_source = inc_date_src
        elif inc.first_published == db_paper.first_published:
            cur_dprio = DATE_TIEBREAK_PRIORITY.get(db_paper.date_source or "", 0)
            inc_dprio = DATE_TIEBREAK_PRIORITY.get(inc_date_src or "", 0)
            if inc_dprio > cur_dprio:
                db_paper.date_source = inc_date_src

    # 3. Longest non-empty abstract (tie-broken by ABSTRACT_TIEBREAK_PRIORITY)
    cur_abs = db_paper.abstract.strip() if db_paper.abstract else ""
    inc_abs = inc.abstract.strip() if inc.abstract else ""
    if inc_abs:
        cur_abs_prio = max((ABSTRACT_TIEBREAK_PRIORITY.get(s, 0) for s in cur_sources), default=0)
        inc_abs_prio = max((ABSTRACT_TIEBREAK_PRIORITY.get(s, 0) for s in inc_sources), default=0)
        if (len(inc_abs), inc_abs_prio) > (len(cur_abs), cur_abs_prio):
            db_paper.abstract = inc_abs

    # 4. Authoritative venue
    inc_venue = inc.venue.strip() if inc.venue else ""
    if inc_venue:
        cur_venue = db_paper.venue.strip() if db_paper.venue else ""
        if (
            not cur_venue
            or inc_max_auth > cur_max_auth
            or (inc_max_auth == cur_max_auth and len(inc_venue) > len(cur_venue))
        ):
            db_paper.venue = inc_venue

    # 5. Maximum citation count
    if inc.citation_count is not None:
        if db_paper.citation_count is None or inc.citation_count > db_paper.citation_count:
            db_paper.citation_count = inc.citation_count

    # 6. External identifiers (guarding unique constraints)
    if inc_doi and db_paper.doi is None and inc_doi not in existing_by_doi:
        db_paper.doi = inc_doi
        existing_by_doi[inc_doi] = db_paper
    if inc_arxiv and db_paper.arxiv_id is None and inc_arxiv not in existing_by_arxiv:
        db_paper.arxiv_id = inc_arxiv
        existing_by_arxiv[inc_arxiv] = db_paper
    if inc_pmid and db_paper.pmid is None and inc_pmid not in existing_by_pmid:
        db_paper.pmid = inc_pmid
        existing_by_pmid[inc_pmid] = db_paper
    if inc_openalex and (db_paper.openalex_id is None or "openalex" in inc_sources):
        db_paper.openalex_id = inc_openalex
    if inc_s2 and (db_paper.s2_id is None or "semantic_scholar" in inc_sources):
        db_paper.s2_id = inc_s2

    # 7. Union of contributing sources
    merged_sources = sorted(set(cur_sources) | set(inc_sources))
    if merged_sources != cur_sources:
        db_paper.sources = merged_sources

    # 8. Differential content_hash check
    new_content_hash = compute_content_hash(db_paper.title, db_paper.abstract)
    db_paper.content_hash = new_content_hash
    return new_content_hash != old_content_hash or db_paper.embedding is None


async def _sync_authors(
    session: AsyncSession,
    author_updates: list[tuple[UUID, list[AuthorIn], bool]],
) -> None:
    """Batch-upsert normalized Author records and synchronize PaperAuthor join rows."""
    if not author_updates:
        return

    needed_norms: dict[str, tuple[str, str | None]] = {}
    prepared_per_paper: list[tuple[UUID, list[tuple[str, str, str | None]], bool]] = []

    for paper_id, authors, replace_existing in author_updates:
        seen_norms: set[str] = set()
        cleaned_list: list[tuple[str, str, str | None]] = []
        for author in authors:
            name_norm, display = _normalize_author_name(author.name)
            if not name_norm or name_norm in seen_norms:
                continue
            seen_norms.add(name_norm)
            orcid = author.orcid.strip() if author.orcid and author.orcid.strip() else None
            cleaned_list.append((name_norm, display, orcid))
            prev = needed_norms.get(name_norm)
            if prev is None or (prev[1] is None and orcid is not None):
                needed_norms[name_norm] = (display, orcid)
        if cleaned_list:
            prepared_per_paper.append((paper_id, cleaned_list, replace_existing))

    if not needed_norms:
        return

    existing_author_rows = (
        (await session.execute(select(Author).where(Author.name_norm.in_(list(needed_norms.keys()))))).scalars().all()
    )
    authors_by_norm: dict[str, Author] = {a.name_norm: a for a in existing_author_rows}

    for name_norm, (display, orcid) in needed_norms.items():
        existing_author = authors_by_norm.get(name_norm)
        if existing_author is None:
            new_author = Author(name_norm=name_norm, display_name=display, orcid=orcid)
            session.add(new_author)
            authors_by_norm[name_norm] = new_author
        elif existing_author.orcid is None and orcid is not None:
            existing_author.orcid = orcid

    await session.flush()

    replace_ids = [pid for pid, _, replace_existing in prepared_per_paper if replace_existing]
    if replace_ids:
        await session.execute(delete(PaperAuthor).where(PaperAuthor.paper_id.in_(replace_ids)))

    pa_values: list[dict[str, object]] = []
    for paper_id, cleaned_list, _ in prepared_per_paper:
        for pos, (name_norm, _, _) in enumerate(cleaned_list):
            author_obj = authors_by_norm[name_norm]
            pa_values.append(
                {
                    "paper_id": paper_id,
                    "author_id": author_obj.id,
                    "position": pos,
                }
            )

    if pa_values:
        stmt = pg_insert(PaperAuthor).values(pa_values).on_conflict_do_nothing(index_elements=["paper_id", "author_id"])
        await session.execute(stmt)


async def upsert_papers(
    session: AsyncSession,
    papers: Sequence[PaperIn],
    embedder: Embedder,
    query_id: UUID | None = None,
) -> list[UUID]:
    """Deduplicate incoming papers against existing DB rows, embed only new/changed content, and link query_results."""
    if not papers:
        return []

    batch_merged = dedup_and_merge(papers)
    if not batch_merged:
        return []

    dois = [d for p in batch_merged if (d := normalize_doi(p.doi)) is not None]
    arxiv_ids = [a for p in batch_merged if (a := strip_arxiv_version(p.arxiv_id)) is not None]
    pmids = [m for p in batch_merged if (m := _normalize_pmid(p.pmid)) is not None]
    title_hashes = list({compute_title_hash(p.title) for p in batch_merged})

    clauses: list[ColumnElement[bool]] = []
    if dois:
        clauses.append(Paper.doi.in_(dois))
    if arxiv_ids:
        clauses.append(Paper.arxiv_id.in_(arxiv_ids))
    if pmids:
        clauses.append(Paper.pmid.in_(pmids))
    if title_hashes:
        clauses.append(Paper.title_hash.in_(title_hashes))

    existing_papers: list[Paper] = []
    if clauses:
        existing_papers = list((await session.execute(select(Paper).where(or_(*clauses)))).scalars().all())

    existing_authors_map: dict[UUID, list[AuthorIn]] = defaultdict(list)
    if existing_papers:
        existing_ids = [p.id for p in existing_papers]
        pa_rows = (
            await session.execute(
                select(PaperAuthor.paper_id, Author.display_name, Author.orcid)
                .join(Author, Author.id == PaperAuthor.author_id)
                .where(PaperAuthor.paper_id.in_(existing_ids))
                .order_by(PaperAuthor.paper_id, PaperAuthor.position.asc())
            )
        ).all()
        for pid, disp_name, orcid in pa_rows:
            existing_authors_map[pid].append(AuthorIn(name=disp_name, orcid=orcid))

    existing_by_doi: dict[str, Paper] = {p.doi: p for p in existing_papers if p.doi is not None}
    existing_by_arxiv: dict[str, Paper] = {p.arxiv_id: p for p in existing_papers if p.arxiv_id is not None}
    existing_by_pmid: dict[str, Paper] = {p.pmid: p for p in existing_papers if p.pmid is not None}
    existing_by_title_hash: dict[bytes, list[Paper]] = defaultdict(list)
    existing_surname_map: dict[UUID, str] = {}
    for p in existing_papers:
        existing_by_title_hash[bytes(p.title_hash)].append(p)
        existing_surname_map[p.id] = extract_first_author_surname(existing_authors_map.get(p.id, []))

    upserted_ids: list[UUID] = []
    seen_upserted: set[UUID] = set()
    to_embed: list[Paper] = []
    seen_to_embed: set[UUID] = set()
    author_updates: list[tuple[UUID, list[AuthorIn], bool]] = []

    for inc in batch_merged:
        inc_doi = normalize_doi(inc.doi)
        inc_arxiv = strip_arxiv_version(inc.arxiv_id)
        inc_pmid = _normalize_pmid(inc.pmid)
        inc_openalex = _normalize_openalex_id(inc.openalex_id)
        inc_s2 = inc.s2_id.strip() if inc.s2_id and inc.s2_id.strip() else None
        inc_title = inc.title.strip() or inc.title
        inc_norm_title = normalize_title(inc_title)
        inc_title_hash = compute_title_hash(inc_title)
        inc_surname = extract_first_author_surname(inc.authors)
        inc_year = inc.first_published.year if inc.first_published is not None else None

        matched: Paper | None = None
        if inc_doi is not None and inc_doi in existing_by_doi:
            matched = existing_by_doi[inc_doi]
        elif inc_arxiv is not None and inc_arxiv in existing_by_arxiv:
            matched = existing_by_arxiv[inc_arxiv]
        elif inc_pmid is not None and inc_pmid in existing_by_pmid:
            matched = existing_by_pmid[inc_pmid]
        elif inc_norm_title and inc_surname and inc_year is not None:
            for candidate in existing_by_title_hash.get(inc_title_hash, []):
                cand_surname = existing_surname_map.get(candidate.id, "")
                cand_year = candidate.first_published.year if candidate.first_published is not None else None
                if cand_surname == inc_surname and cand_year is not None and abs(cand_year - inc_year) <= 1:
                    matched = candidate
                    break

        if matched is None:
            inc_sources = sorted(set(_extract_sources(inc.source)))
            inc_primary = _primary_source(inc.source)
            inc_date_src = inc.date_source or (inc_primary if inc_primary != "unknown" else None)
            clean_abs = inc.abstract.strip() if inc.abstract and inc.abstract.strip() else None
            clean_venue = inc.venue.strip() if inc.venue and inc.venue.strip() else None

            new_paper = Paper(
                id=uuid4(),
                doi=inc_doi if inc_doi and inc_doi not in existing_by_doi else None,
                arxiv_id=inc_arxiv if inc_arxiv and inc_arxiv not in existing_by_arxiv else None,
                pmid=inc_pmid if inc_pmid and inc_pmid not in existing_by_pmid else None,
                openalex_id=inc_openalex,
                s2_id=inc_s2,
                title=inc_title,
                abstract=clean_abs,
                first_published=inc.first_published,
                date_source=inc_date_src if inc.first_published is not None else None,
                venue=clean_venue,
                citation_count=inc.citation_count,
                sources=inc_sources,
                title_hash=inc_title_hash,
                content_hash=compute_content_hash(inc_title, clean_abs),
            )
            session.add(new_paper)

            if new_paper.doi is not None:
                existing_by_doi[new_paper.doi] = new_paper
            if new_paper.arxiv_id is not None:
                existing_by_arxiv[new_paper.arxiv_id] = new_paper
            if new_paper.pmid is not None:
                existing_by_pmid[new_paper.pmid] = new_paper
            existing_by_title_hash[inc_title_hash].append(new_paper)
            existing_surname_map[new_paper.id] = inc_surname
            if inc.authors:
                existing_authors_map[new_paper.id] = list(inc.authors)
                author_updates.append((new_paper.id, list(inc.authors), False))

            to_embed.append(new_paper)
            seen_to_embed.add(new_paper.id)
            target_id = new_paper.id
        else:
            needs_embed = _merge_into_existing_paper(
                matched,
                inc,
                inc_doi=inc_doi,
                inc_arxiv=inc_arxiv,
                inc_pmid=inc_pmid,
                inc_openalex=inc_openalex,
                inc_s2=inc_s2,
                existing_by_doi=existing_by_doi,
                existing_by_arxiv=existing_by_arxiv,
                existing_by_pmid=existing_by_pmid,
            )
            cur_authors = existing_authors_map.get(matched.id, [])
            if inc.authors and len(inc.authors) > len(cur_authors):
                existing_authors_map[matched.id] = list(inc.authors)
                existing_surname_map[matched.id] = inc_surname
                author_updates.append((matched.id, list(inc.authors), bool(cur_authors)))
            elif inc.authors and any(a.orcid for a in inc.authors):
                author_updates.append((matched.id, list(inc.authors), False))

            if needs_embed and matched.id not in seen_to_embed:
                to_embed.append(matched)
                seen_to_embed.add(matched.id)
            target_id = matched.id

        if target_id not in seen_upserted:
            seen_upserted.add(target_id)
            upserted_ids.append(target_id)

    if to_embed:
        texts = [format_paper_text(p.title, p.abstract) for p in to_embed]
        vectors = await asyncio.to_thread(embedder.embed_texts, texts)
        for paper_obj, vec in zip(to_embed, vectors, strict=True):
            paper_obj.embedding = vec

    await session.flush()
    await _sync_authors(session, author_updates)

    if query_id is not None and upserted_ids:
        qr_values = [{"query_id": query_id, "paper_id": pid} for pid in upserted_ids]
        qr_stmt = (
            pg_insert(QueryResult).values(qr_values).on_conflict_do_nothing(index_elements=["query_id", "paper_id"])
        )
        await session.execute(qr_stmt)

    await session.flush()
    logger.info(
        "papers_upserted",
        query_id=str(query_id) if query_id else None,
        incoming_count=len(papers),
        deduped_count=len(upserted_ids),
        embedded_count=len(to_embed),
    )
    return upserted_ids
