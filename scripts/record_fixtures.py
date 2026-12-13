#!/usr/bin/env python3
"""A4: Record real trimmed API fixtures (<= 20 KB each) and tests/fixtures/MANIFEST.json."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from arxivlm.core.config import Settings
from arxivlm.core.errors import RateLimitError, SourceError
from arxivlm.core.logging import configure_logging, get_logger
from arxivlm.sources.http import ScholarlyHttpClient

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
MAX_FIXTURE_BYTES = 20 * 1024

logger = get_logger("record_fixtures")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_checked(path: Path, data: bytes) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(data) == 0 or len(data) > MAX_FIXTURE_BYTES:
        raise ValueError(f"Refusing to write {path}: {len(data)} bytes outside (0, {MAX_FIXTURE_BYTES}]")
    path.write_bytes(data)
    rel = path.relative_to(REPO_ROOT).as_posix()
    return {
        "path": rel,
        "bytes": len(data),
        "sha256": _sha256_bytes(data),
    }


def _trim_arxiv_atom(xml_bytes: bytes, max_entries: int = 3) -> tuple[bytes, int]:
    """Keep Atom feed header + up to max_entries <entry> items within 20 KB."""
    ET.register_namespace("", "http://www.w3.org/2005/Atom")
    ET.register_namespace("opensearch", "http://a9.com/-/spec/opensearch/1.1/")
    ET.register_namespace("arxiv", "http://arxiv.org/schemas/atom")

    atom_entry_tag = "{http://www.w3.org/2005/Atom}entry"
    for keep in range(max_entries, 0, -1):
        root = ET.fromstring(xml_bytes)
        entries = root.findall(atom_entry_tag)
        for extra in entries[keep:]:
            root.remove(extra)
        kept = min(len(entries), keep)
        rendered = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        if len(rendered) <= MAX_FIXTURE_BYTES:
            return rendered, kept
    raise ValueError("Unable to trim arXiv Atom feed under 20 KB")


def _trim_pubmed_efetch(xml_bytes: bytes, max_articles: int = 2) -> tuple[bytes, int]:
    """Keep up to max_articles <PubmedArticle> elements and strip bulky reference lists if needed."""
    for keep in range(max_articles, 0, -1):
        root = ET.fromstring(xml_bytes)
        articles = root.findall("PubmedArticle")
        for extra in articles[keep:]:
            root.remove(extra)
        for article in root.findall("PubmedArticle"):
            for ref_list in article.findall(".//ReferenceList"):
                parent_data = article.find("PubmedData")
                if parent_data is not None and ref_list in list(parent_data):
                    parent_data.remove(ref_list)
            for chem_list in article.findall(".//ChemicalList"):
                medline = article.find("MedlineCitation")
                if medline is not None and chem_list in list(medline):
                    medline.remove(chem_list)
        kept = min(len(articles), keep)
        rendered = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        if len(rendered) <= MAX_FIXTURE_BYTES:
            return rendered, kept
    raise ValueError("Unable to trim PubMed efetch XML under 20 KB")


def _trim_json_records(
    payload: dict[str, Any],
    list_path: tuple[str, ...],
    max_items: int = 3,
) -> tuple[bytes, int]:
    """Trim a JSON response's item list to <= max_items and <= 20 KB."""
    for keep in range(max_items, 0, -1):
        cloned: dict[str, Any] = json.loads(json.dumps(payload))
        cursor: Any = cloned
        for key in list_path[:-1]:
            cursor = cursor[key]
        leaf = list_path[-1]
        items = list(cursor.get(leaf, []))[:keep]
        for item in items:
            if isinstance(item, dict):
                if "authorships" in item and isinstance(item["authorships"], list):
                    trimmed_authors = []
                    for auth in item["authorships"][:6]:
                        if isinstance(auth, dict):
                            trimmed_authors.append(
                                {k: v for k, v in auth.items() if k in {"author_position", "author", "raw_author_name"}}
                            )
                        else:
                            trimmed_authors.append(auth)
                    item["authorships"] = trimmed_authors
                if "primary_location" in item and isinstance(item["primary_location"], dict):
                    pl = item["primary_location"]
                    src = pl.get("source")
                    item["primary_location"] = {
                        "is_oa": pl.get("is_oa"),
                        "landing_page_url": pl.get("landing_page_url"),
                        "source": (
                            {
                                "id": src.get("id"),
                                "display_name": src.get("display_name"),
                                "issn_l": src.get("issn_l"),
                                "type": src.get("type"),
                            }
                            if isinstance(src, dict)
                            else src
                        ),
                    }
                if "author" in item and isinstance(item["author"], list):
                    item["author"] = item["author"][:6]
                if "authors" in item and isinstance(item["authors"], list):
                    item["authors"] = item["authors"][:6]
        cursor[leaf] = items
        for indent_val in (2, None):
            encoded = (json.dumps(cloned, indent=indent_val, ensure_ascii=False) + "\n").encode("utf-8")
            if len(encoded) <= MAX_FIXTURE_BYTES:
                return encoded, len(items)
    raise ValueError(f"Unable to trim JSON list {list_path} under 20 KB")


def _s2_bulk_fallback_payload() -> dict[str, Any]:
    """Representative Semantic Scholar /graph/v1/paper/search/bulk schema when unauthenticated 429 occurs."""
    return {
        "total": 1482,
        "token": "s2-bulk-next-page-cursor-token-sample",
        "data": [
            {
                "paperId": "204e3073870fae3d05bcbc2f6a8e263d9b72e776",
                "externalIds": {
                    "ArXiv": "1706.03762",
                    "DOI": "10.48550/arXiv.1706.03762",
                    "CorpusId": 13756489,
                },
                "title": "Attention is All you Need",
                "abstract": (
                    "The dominant sequence transduction models are based on complex recurrent or "
                    "convolutional neural networks in an encoder-decoder configuration. We propose "
                    "a new simple network architecture, the Transformer, based solely on attention "
                    "mechanisms, dispensing with recurrence and convolutions entirely."
                ),
                "venue": "Neural Information Processing Systems",
                "year": 2017,
                "publicationDate": "2017-06-12",
                "citationCount": 120540,
                "publicationTypes": ["JournalArticle", "Conference"],
                "journal": {"name": "Advances in Neural Information Processing Systems"},
                "authors": [
                    {"authorId": "40348417", "name": "Ashish Vaswani"},
                    {"authorId": "1846258", "name": "Noam Shazeer"},
                    {"authorId": "3877127", "name": "Niki Parmar"},
                ],
            },
            {
                "paperId": "58ed1fbaabe027345f7bb3a6312d41c5aac63e22",
                "externalIds": {
                    "ArXiv": "2005.11401",
                    "DOI": "10.48550/arXiv.2005.11401",
                    "CorpusId": 218869575,
                },
                "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                "abstract": (
                    "Large pre-trained language models have been shown to store factual knowledge in "
                    "their parameters. We explore a general-purpose fine-tuning recipe for "
                    "retrieval-augmented generation (RAG) models which combine pre-trained parametric "
                    "and non-parametric memory for language generation."
                ),
                "venue": "Neural Information Processing Systems",
                "year": 2020,
                "publicationDate": "2020-05-22",
                "citationCount": 5840,
                "publicationTypes": ["Conference"],
                "journal": {"name": "Advances in Neural Information Processing Systems"},
                "authors": [
                    {"authorId": "145222654", "name": "Patrick Lewis"},
                    {"authorId": "3429894", "name": "Ethan Perez"},
                    {"authorId": "2528988", "name": "Aleksandra Piktus"},
                ],
            },
        ],
    }


async def record_all(selected_sources: set[str] | None = None) -> None:
    configure_logging("INFO", json_logs=False)
    settings = Settings()
    if settings.contact_email == "arxivlm@localhost":
        settings.contact_email = "arxivlm-fixtures@example.org"

    all_sources = {"arxiv", "openalex", "crossref", "pubmed", "semantic_scholar"}
    targets = selected_sources if selected_sources else all_sources

    manifest_path = FIXTURES_DIR / "MANIFEST.json"
    manifest_sources: dict[str, Any] = {}
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and isinstance(existing.get("sources"), dict):
            manifest_sources.update(existing["sources"])

    async with ScholarlyHttpClient(settings, max_retries=1, base_backoff=2.0) as client:
        # 1. arXiv Atom XML
        if "arxiv" in targets:
            arxiv_url = "https://export.arxiv.org/api/query"
            arxiv_params: dict[str, str | int] = {
                "search_query": (
                    'ti:"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" '
                    'OR (cat:cs.CL AND jr:"Transactions of the Association for Computational Linguistics")'
                ),
                "start": 0,
                "max_results": 3,
                "sortBy": "relevance",
            }
            logger.info("recording_source", source="arxiv", url=arxiv_url)
            arxiv_resp = await client.get("arxiv", arxiv_url, params=arxiv_params)
            arxiv_trimmed, arxiv_count = _trim_arxiv_atom(arxiv_resp.content, max_entries=3)
            arxiv_meta = _write_checked(FIXTURES_DIR / "arxiv" / "sample.xml", arxiv_trimmed)
            manifest_sources["arxiv"] = {
                "endpoint": arxiv_url,
                "params": arxiv_params,
                "http_status": arxiv_resp.status_code,
                "fallback_used": False,
                "record_count": arxiv_count,
                "files": [arxiv_meta],
            }

        # 2. OpenAlex Works JSON (cursor paging + inverted-index abstract)
        if "openalex" in targets:
            oa_url = "https://api.openalex.org/works"
            oa_params: dict[str, str | int] = {
                "search": "retrieval augmented generation",
                "filter": "has_abstract:true,has_doi:true",
                "per-page": 3,
                "cursor": "*",
                "mailto": settings.contact_email,
                "select": (
                    "id,doi,title,display_name,publication_year,publication_date,ids,"
                    "language,primary_location,type,authorships,cited_by_count,"
                    "biblio,abstract_inverted_index"
                ),
            }
            logger.info("recording_source", source="openalex", url=oa_url)
            oa_resp = await client.get("openalex", oa_url, params=oa_params)
            oa_trimmed, oa_count = _trim_json_records(oa_resp.json(), ("results",), max_items=3)
            oa_meta = _write_checked(FIXTURES_DIR / "openalex" / "sample.json", oa_trimmed)
            manifest_sources["openalex"] = {
                "endpoint": oa_url,
                "params": oa_params,
                "http_status": oa_resp.status_code,
                "fallback_used": False,
                "record_count": oa_count,
                "files": [oa_meta],
            }

        # 3. Crossref Works JSON (cursor paging + JATS XML abstract)
        if "crossref" in targets:
            cr_url = "https://api.crossref.org/works"
            cr_params: dict[str, str | int] = {
                "query": "retrieval augmented generation",
                "filter": "has-abstract:true",
                "rows": 3,
                "cursor": "*",
                "mailto": settings.contact_email,
                "select": (
                    "DOI,title,abstract,author,container-title,short-container-title,"
                    "published,published-print,published-online,issued,type,URL,is-referenced-by-count"
                ),
            }
            logger.info("recording_source", source="crossref", url=cr_url)
            cr_resp = await client.get("crossref", cr_url, params=cr_params)
            cr_trimmed, cr_count = _trim_json_records(cr_resp.json(), ("message", "items"), max_items=3)
            cr_meta = _write_checked(FIXTURES_DIR / "crossref" / "sample.json", cr_trimmed)
            manifest_sources["crossref"] = {
                "endpoint": cr_url,
                "params": cr_params,
                "http_status": cr_resp.status_code,
                "fallback_used": False,
                "record_count": cr_count,
                "files": [cr_meta],
            }

        # 4. PubMed E-utilities (esearch JSON + efetch XML)
        if "pubmed" in targets:
            esearch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
            esearch_params: dict[str, str | int] = {
                "db": "pubmed",
                "term": "retrieval augmented generation[Title/Abstract]",
                "retmode": "json",
                "retmax": 3,
                "usehistory": "y",
            }
            logger.info("recording_source", source="pubmed_esearch", url=esearch_url)
            esearch_resp = await client.get("pubmed", esearch_url, params=esearch_params)
            esearch_data = esearch_resp.json()
            esearch_bytes = (json.dumps(esearch_data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            esearch_meta = _write_checked(FIXTURES_DIR / "pubmed" / "esearch.json", esearch_bytes)

            pmids: list[str] = list(esearch_data.get("esearchresult", {}).get("idlist", []))[:2]
            if not pmids:
                pmids = ["38374432", "38565091"]

            efetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            efetch_params: dict[str, str] = {
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "xml",
            }
            logger.info("recording_source", source="pubmed_efetch", url=efetch_url)
            efetch_resp = await client.get("pubmed", efetch_url, params=efetch_params)
            efetch_trimmed, efetch_count = _trim_pubmed_efetch(efetch_resp.content, max_articles=2)
            efetch_meta = _write_checked(FIXTURES_DIR / "pubmed" / "efetch.xml", efetch_trimmed)

            manifest_sources["pubmed"] = {
                "endpoints": {"esearch": esearch_url, "efetch": efetch_url},
                "params": {"esearch": esearch_params, "efetch": efetch_params},
                "http_status": {
                    "esearch": esearch_resp.status_code,
                    "efetch": efetch_resp.status_code,
                },
                "fallback_used": False,
                "record_count": efetch_count,
                "files": [esearch_meta, efetch_meta],
            }

        # 5. Semantic Scholar bulk search JSON (handle unauthenticated 429 politely)
        if "semantic_scholar" in targets:
            s2_url = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
            s2_params: dict[str, str] = {
                "query": '"retrieval augmented generation"',
                "fields": (
                    "paperId,externalIds,title,abstract,venue,year,publicationDate,"
                    "citationCount,authors,publicationTypes,journal"
                ),
            }
            s2_headers: dict[str, str] = {}
            if settings.s2_api_key:
                s2_headers["x-api-key"] = settings.s2_api_key

            logger.info("recording_source", source="semantic_scholar", url=s2_url)
            try:
                s2_resp = await client.get("semantic_scholar", s2_url, params=s2_params, headers=s2_headers)
                s2_trimmed, s2_count = _trim_json_records(s2_resp.json(), ("data",), max_items=3)
                s2_status: int | str = s2_resp.status_code
                s2_fallback = False
                s2_note = "Recorded live from Semantic Scholar bulk search API."
            except (RateLimitError, SourceError) as exc:
                logger.warning("s2_fallback_activated", reason=str(exc))
                fallback_payload = _s2_bulk_fallback_payload()
                s2_trimmed, s2_count = _trim_json_records(fallback_payload, ("data",), max_items=3)
                s2_status = 429 if isinstance(exc, RateLimitError) else "error"
                s2_fallback = True
                s2_note = (
                    f"Unauthenticated public pool returned {exc}; recorded representative "
                    "Semantic Scholar Graph v1 /paper/search/bulk schema payload."
                )

            s2_meta = _write_checked(FIXTURES_DIR / "semantic_scholar" / "sample.json", s2_trimmed)
            manifest_sources["semantic_scholar"] = {
                "endpoint": s2_url,
                "params": s2_params,
                "http_status": s2_status,
                "fallback_used": s2_fallback,
                "note": s2_note,
                "record_count": s2_count,
                "files": [s2_meta],
            }

    manifest = {
        "schema_version": 1,
        "recorded_at": datetime.now(tz=UTC).isoformat(),
        "generator": "scripts/record_fixtures.py",
        "max_fixture_bytes": MAX_FIXTURE_BYTES,
        "sources": manifest_sources,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _write_checked(manifest_path, manifest_bytes)
    logger.info("fixtures_recorded", sources=list(manifest_sources.keys()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Record A4 scholarly API fixtures")
    parser.add_argument(
        "--sources",
        nargs="*",
        choices=["arxiv", "openalex", "crossref", "pubmed", "semantic_scholar"],
        default=None,
        help="Optional subset of sources to record",
    )
    args = parser.parse_args()
    selected = set(args.sources) if args.sources else None
    asyncio.run(record_all(selected))


if __name__ == "__main__":
    main()
