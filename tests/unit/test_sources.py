"""Spec tests for T-003: 5 official scholarly API adapters against A4 recorded fixtures."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest
import respx

from arxivlm.core.config import Settings
from arxivlm.core.schemas import PaperIn, QueryFilters, QueryPlan, RawPaper
from arxivlm.sources.base import SourceAdapter
from arxivlm.sources.http import ScholarlyHttpClient


@pytest.fixture
def fast_settings() -> Settings:
    """Return Settings with fast in-memory rate limiters and deterministic polite contact metadata."""
    return Settings(
        _env_file=None,
        contact_email="tester@example.org",
        openalex_api_key="oa-test-key",
        s2_api_key="s2-test-key",
        ncbi_api_key="ncbi-test-key",
        http_max_retries=1,
        http_base_backoff_seconds=0.0,
        arxiv_max_rate=100.0,
        arxiv_time_period=1.0,
        openalex_max_rate=100.0,
        openalex_time_period=1.0,
        crossref_max_rate=100.0,
        crossref_time_period=1.0,
        s2_max_rate=100.0,
        s2_time_period=1.0,
        pubmed_max_rate=100.0,
        pubmed_api_key_max_rate=100.0,
        pubmed_time_period=1.0,
    )


@pytest.fixture
def sample_plan() -> QueryPlan:
    """Return a representative QueryPlan with filters for adapter search tests."""
    return QueryPlan(
        intent="survey retrieval augmented generation methods",
        language="en",
        semantic_query="retrieval augmented generation for knowledge-intensive NLP",
        filters=QueryFilters(year_from=2020, year_to=2026),
    )


def test_adapters_implement_protocol_and_default_factory(fast_settings: Settings) -> None:
    """All 5 adapter classes implement SourceAdapter and build_default_adapters returns all 5."""
    from arxivlm.sources import build_default_adapters
    from arxivlm.sources.arxiv import ArxivAdapter
    from arxivlm.sources.crossref import CrossrefAdapter
    from arxivlm.sources.openalex import OpenAlexAdapter
    from arxivlm.sources.pubmed import PubMedAdapter
    from arxivlm.sources.semantic_scholar import SemanticScholarAdapter

    http_client = ScholarlyHttpClient(settings=fast_settings)

    arxiv = ArxivAdapter(http_client)
    openalex = OpenAlexAdapter(http_client, mailto="tester@example.org", api_key="oa-key")
    crossref = CrossrefAdapter(http_client, mailto="tester@example.org")
    s2 = SemanticScholarAdapter(http_client, api_key="s2-key")
    pubmed = PubMedAdapter(http_client, api_key="ncbi-key")

    for adapter, expected_name in (
        (arxiv, "arxiv"),
        (openalex, "openalex"),
        (crossref, "crossref"),
        (s2, "semantic_scholar"),
        (pubmed, "pubmed"),
    ):
        assert isinstance(adapter, SourceAdapter)
        assert adapter.name == expected_name

    defaults = build_default_adapters(http_client, settings=fast_settings)
    assert len(defaults) == 5
    assert all(isinstance(a, SourceAdapter) for a in defaults)
    assert {a.name for a in defaults} == {"arxiv", "openalex", "crossref", "semantic_scholar", "pubmed"}

    defaults_no_settings = build_default_adapters(http_client)
    assert len(defaults_no_settings) == 5


async def test_arxiv_adapter_search_and_to_paper(
    fixtures_dir: Path,
    fast_settings: Settings,
    sample_plan: QueryPlan,
) -> None:
    """ArxivAdapter parses recorded Atom XML fixture, strips version, maps DOI/journal_ref, and paginates."""
    from arxivlm.sources.arxiv import ArxivAdapter

    xml_bytes = (fixtures_dir / "arxiv" / "sample.xml").read_bytes()

    with respx.mock(assert_all_called=True) as router:
        route = router.get("https://export.arxiv.org/api/query").mock(
            return_value=httpx.Response(200, content=xml_bytes, headers={"Content-Type": "application/atom+xml"})
        )

        async with ScholarlyHttpClient(settings=fast_settings) as http_client:
            adapter = ArxivAdapter(http_client)
            page = await adapter.search(sample_plan, limit=3, since_date=date(2020, 5, 1))
            assert len(page.items) == 3
            assert page.total_estimated == 54
            assert page.next_cursor is not None

            # Verify date range & pagination query parameters on first & second page requests
            first_params = dict(route.calls[0].request.url.params)
            assert first_params.get("max_results") == "3"
            assert first_params.get("start") in {"0", None}
            assert "submittedDate:" in first_params.get("search_query", "")
            assert "20200501" in first_params.get("search_query", "")

            await adapter.search(sample_plan, cursor=page.next_cursor, limit=3)
            second_params = dict(route.calls[1].request.url.params)
            assert second_params.get("start") == "3"

            papers = [adapter.to_paper(item) for item in page.items]

    assert all(isinstance(p, PaperIn) and p.source == "arxiv" for p in papers)

    # Record 0: 2005.11401v4 -> 2005.11401, v1 published date, 12 authors, no DOI/journal_ref
    assert papers[0].arxiv_id == "2005.11401"
    assert papers[0].title == "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
    assert papers[0].abstract is not None and papers[0].abstract.startswith("Large pre-trained language models")
    assert papers[0].first_published == date(2020, 5, 22)
    assert papers[0].date_source == "arxiv"
    assert len(papers[0].authors) == 12
    assert "Lewis" in papers[0].authors[0].name
    assert papers[0].doi is None
    assert papers[0].venue is None

    # Record 1 & 2: DOI normalized + journal_ref mapped to venue
    assert papers[1].arxiv_id == "2010.10453"
    assert papers[1].doi == "10.1162/tacl_a_00357"
    assert papers[1].venue == "Transactions of the Association for Computational Linguistics, 2021"

    assert papers[2].arxiv_id == "2507.11408"
    assert papers[2].doi == "10.1162/tacl.a.729"
    assert papers[2].venue == "Transactions of the Association for Computational Linguistics (2026) 14"


async def test_openalex_adapter_search_and_to_paper(
    fixtures_dir: Path,
    fast_settings: Settings,
    sample_plan: QueryPlan,
) -> None:
    """OpenAlexAdapter uses cursor paging, mailto/api_key, rebuilds inverted-index abstract, maps ORCID/IDs."""
    from arxivlm.sources.openalex import OpenAlexAdapter

    json_bytes = (fixtures_dir / "openalex" / "sample.json").read_bytes()

    with respx.mock(assert_all_called=True) as router:
        route = router.get("https://api.openalex.org/works").mock(
            return_value=httpx.Response(200, content=json_bytes, headers={"Content-Type": "application/json"})
        )

        async with ScholarlyHttpClient(settings=fast_settings) as http_client:
            adapter = OpenAlexAdapter(http_client, mailto="tester@example.org", api_key="oa-secret")
            page = await adapter.search(sample_plan, limit=3, since_date=date(2023, 1, 15))
            assert len(page.items) == 3
            assert page.total_estimated == 224357
            assert (
                page.next_cursor
                == "IlsyNjcuNTcwOCwgMTcwNDA2NzIwMDAwMCwgJ2h0dHBzOi8vb3BlbmFsZXgub3JnL1c0NDAyNjcwMjkwJ10i"
            )

            req_params = dict(route.calls[0].request.url.params)
            assert req_params.get("cursor") == "*"
            assert req_params.get("per-page") == "3" or req_params.get("per_page") == "3"
            assert req_params.get("mailto") == "tester@example.org"
            assert req_params.get("api_key") == "oa-secret"
            assert "2023-01-15" in req_params.get("filter", "") or "2023" in req_params.get("filter", "")

            await adapter.search(sample_plan, cursor=page.next_cursor, limit=3)
            second_params = dict(route.calls[1].request.url.params)
            assert second_params.get("cursor") == page.next_cursor

            papers = [adapter.to_paper(item) for item in page.items]

            # Verify PMID mapping when OpenAlex ids block includes pmid URL
            with_pmid = RawPaper(
                source="openalex",
                external_id="W123",
                payload={
                    **page.items[0].payload,
                    "ids": {
                        **page.items[0].payload.get("ids", {}),
                        "pmid": "https://pubmed.ncbi.nlm.nih.gov/38123456",
                    },
                },
            )
            paper_with_pmid = adapter.to_paper(with_pmid)

    assert all(isinstance(p, PaperIn) and p.source == "openalex" for p in papers)
    assert papers[0].openalex_id is not None and "W4389519118" in papers[0].openalex_id
    assert papers[0].doi == "10.18653/v1/2023.emnlp-main.495"
    assert papers[0].title == "Active Retrieval Augmented Generation"
    assert papers[0].abstract is not None
    assert papers[0].abstract.startswith("Despite the remarkable ability of large language models (LMs)")
    assert papers[0].venue == "Conference on Empirical Methods in Natural Language Processing (EMNLP)"
    assert papers[0].first_published == date(2023, 1, 1)
    assert papers[0].date_source == "openalex"
    assert papers[0].citation_count == 2049
    assert papers[0].authors[0].orcid is not None and "0000-0002-0315-6727" in papers[0].authors[0].orcid
    assert paper_with_pmid.pmid == "38123456"


async def test_crossref_adapter_search_and_to_paper(
    fixtures_dir: Path,
    fast_settings: Settings,
    sample_plan: QueryPlan,
) -> None:
    """CrossrefAdapter paginates with cursor & mailto, strips JATS tags, and picks earliest publication date."""
    from arxivlm.sources.crossref import CrossrefAdapter

    json_bytes = (fixtures_dir / "crossref" / "sample.json").read_bytes()

    with respx.mock(assert_all_called=True) as router:
        route = router.get("https://api.crossref.org/works").mock(
            return_value=httpx.Response(200, content=json_bytes, headers={"Content-Type": "application/json"})
        )

        async with ScholarlyHttpClient(settings=fast_settings) as http_client:
            adapter = CrossrefAdapter(http_client, mailto="tester@example.org")
            page = await adapter.search(sample_plan, limit=3, since_date=date(2021, 6, 1))
            assert len(page.items) == 3
            assert page.total_estimated == 273664
            assert page.next_cursor == "MTAyNzU2ODcwMTAwMCwxMC4xMDE2JTJGMDAxNC01NzkzJTI4ODklMjk4MTgxNy00"

            req_params = dict(route.calls[0].request.url.params)
            assert req_params.get("cursor") == "*"
            assert req_params.get("rows") == "3"
            assert req_params.get("mailto") == "tester@example.org"
            assert "2021-06-01" in req_params.get("filter", "") or "2021" in req_params.get("filter", "")

            await adapter.search(sample_plan, cursor=page.next_cursor, limit=3)
            second_params = dict(route.calls[1].request.url.params)
            assert second_params.get("cursor") == page.next_cursor

            papers = [adapter.to_paper(item) for item in page.items]

    assert all(isinstance(p, PaperIn) and p.source == "crossref" for p in papers)
    assert papers[0].doi == "10.1016/0014-5793(94)00641-5"
    assert papers[0].title == "Hydroxyl radical generation in skeletal muscle atrophied by immobilization"
    assert papers[0].venue == "FEBS Letters"
    assert papers[0].abstract is not None
    assert "<jats:" not in papers[0].abstract
    assert papers[0].abstract.startswith("Male Wistar rats")
    # published-print [1994, 8] is earlier than published-online [2001, 10, 18]
    assert papers[0].first_published == date(1994, 8, 1)
    assert papers[0].date_source == "crossref"
    assert papers[0].citation_count == 48

    # Item 1 has full [1992, 7, 27] print/issued date vs [2002, 1, 16] online date
    assert papers[1].doi == "10.1016/0014-5793(92)80911-y"
    assert papers[1].first_published == date(1992, 7, 27)
    assert "Halliwell" in papers[1].authors[0].name


async def test_semantic_scholar_adapter_search_and_to_paper(
    fixtures_dir: Path,
    fast_settings: Settings,
    sample_plan: QueryPlan,
) -> None:
    """SemanticScholarAdapter uses /paper/search/bulk token cursor, year filter, and maps DOI/ArXiv/PubMed IDs."""
    from arxivlm.sources.semantic_scholar import SemanticScholarAdapter

    json_bytes = (fixtures_dir / "semantic_scholar" / "sample.json").read_bytes()

    with respx.mock(assert_all_called=True) as router:
        route = router.get("https://api.semanticscholar.org/graph/v1/paper/search/bulk").mock(
            return_value=httpx.Response(200, content=json_bytes, headers={"Content-Type": "application/json"})
        )

        async with ScholarlyHttpClient(settings=fast_settings) as http_client:
            adapter = SemanticScholarAdapter(http_client, api_key="s2-secret")
            page = await adapter.search(sample_plan, limit=3, since_date=date(2022, 3, 1))
            assert len(page.items) == 3
            assert page.total_estimated == 19293
            assert page.next_cursor is not None and page.next_cursor.startswith("PCOKWVSK")

            first_req = route.calls[0].request
            first_params = dict(first_req.url.params)
            assert first_req.headers.get("x-api-key") == "s2-secret"
            fields_param = first_params.get("fields", "")
            for required_field in (
                "title",
                "abstract",
                "authors",
                "venue",
                "publicationDate",
                "year",
                "citationCount",
                "externalIds",
            ):
                assert required_field in fields_param
            date_filter = first_params.get("publicationDateOrYear", "") + first_params.get("year", "")
            assert "2022" in date_filter or "2020" in date_filter

            await adapter.search(sample_plan, cursor=page.next_cursor, limit=3)
            second_params = dict(route.calls[1].request.url.params)
            assert second_params.get("token") == page.next_cursor

            papers = [adapter.to_paper(item) for item in page.items]

            enriched_raw = RawPaper(
                source="semantic_scholar",
                external_id="s2-ext-test",
                payload={
                    **page.items[1].payload,
                    "paperId": "s2-ext-test",
                    "externalIds": {
                        "DOI": "https://doi.org/10.1000/S2.TEST",
                        "ArXiv": "2401.01234v2",
                        "PubMed": "38999111",
                    },
                },
            )
            enriched_paper = adapter.to_paper(enriched_raw)

    assert all(isinstance(p, PaperIn) and p.source == "semantic_scholar" for p in papers)
    assert papers[0].s2_id == "000c10948b78410fe2da06e5d7ea6df989b7f148"
    assert papers[0].doi == "10.18653/2026.emnlp-industry.40"
    assert papers[0].citation_count == 1
    assert papers[1].first_published == date(2026, 9, 1)
    assert papers[1].date_source == "semantic_scholar"

    assert enriched_paper.doi == "10.1000/s2.test"
    assert enriched_paper.arxiv_id == "2401.01234"
    assert enriched_paper.pmid == "38999111"


async def test_pubmed_adapter_search_to_paper_and_batching(
    fixtures_dir: Path,
    fast_settings: Settings,
    sample_plan: QueryPlan,
) -> None:
    """PubMedAdapter chains esearch -> efetch (batches <= 200) and parses structured PubmedArticle XML."""
    from arxivlm.sources.pubmed import PubMedAdapter

    esearch_bytes = (fixtures_dir / "pubmed" / "esearch.json").read_bytes()
    efetch_bytes = (fixtures_dir / "pubmed" / "efetch.xml").read_bytes()

    with respx.mock(assert_all_called=True) as router:
        esearch_route = router.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").mock(
            return_value=httpx.Response(200, content=esearch_bytes, headers={"Content-Type": "application/json"})
        )
        efetch_route = router.route(url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi").mock(
            return_value=httpx.Response(200, content=efetch_bytes, headers={"Content-Type": "application/xml"})
        )

        async with ScholarlyHttpClient(settings=fast_settings) as http_client:
            adapter = PubMedAdapter(http_client, api_key="ncbi-secret")
            page = await adapter.search(sample_plan, limit=3, since_date=date(2024, 2, 15))
            assert len(page.items) == 2
            assert page.total_estimated == 1296
            assert page.next_cursor is not None

            es_params = dict(esearch_route.calls[0].request.url.params)
            assert es_params.get("db") == "pubmed"
            assert es_params.get("retmode") == "json"
            assert es_params.get("api_key") == "ncbi-secret"
            combined_date_query = (
                es_params.get("mindate", "") + es_params.get("maxdate", "") + es_params.get("term", "")
            )
            assert "2024" in combined_date_query

            await adapter.search(sample_plan, cursor=page.next_cursor, limit=3)
            es_second_params = dict(esearch_route.calls[1].request.url.params)
            assert es_second_params.get("retstart") not in {None, "0"}

            papers = [adapter.to_paper(item) for item in page.items]

    assert efetch_route.call_count >= 2
    assert all(isinstance(p, PaperIn) and p.source == "pubmed" for p in papers)

    assert papers[0].pmid == "43174381"
    assert papers[0].doi == "10.3390/diagnostics16233986"
    assert papers[0].title.startswith("CARDIA-TR: Faithful, Guideline-Grounded Explanation")
    assert papers[0].venue == "Diagnostics (Basel, Switzerland)"
    assert papers[0].first_published == date(2026, 11, 26)
    assert papers[0].date_source == "pubmed"
    assert "Karakaya" in papers[0].authors[0].name

    # Second article has 4 structured AbstractText sections
    assert papers[1].pmid == "43173735"
    assert papers[1].doi == "10.3390/healthcare14234200"
    assert papers[1].venue == "Healthcare (Basel, Switzerland)"
    assert papers[1].first_published == date(2026, 12, 4)
    assert papers[1].abstract is not None
    assert "Structured previsit information" in papers[1].abstract
    assert "Self-selected platform users" in papers[1].abstract

    # Verify efetch batches >200 IDs into chunks of <= 200
    many_ids = [str(40000000 + i) for i in range(250)]
    large_esearch = {
        "esearchresult": {
            "count": "250",
            "retmax": "250",
            "retstart": "0",
            "querykey": "1",
            "webenv": "MCID_batch_test",
            "idlist": many_ids,
        }
    }
    with respx.mock(assert_all_called=True) as batch_router:
        batch_router.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").mock(
            return_value=httpx.Response(200, json=large_esearch)
        )
        batch_efetch = batch_router.route(url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi").mock(
            return_value=httpx.Response(200, content=efetch_bytes, headers={"Content-Type": "application/xml"})
        )

        async with ScholarlyHttpClient(settings=fast_settings) as http_client:
            adapter = PubMedAdapter(http_client, api_key="ncbi-secret")
            await adapter.search(sample_plan, limit=250)

        assert batch_efetch.call_count == 2
        for call in batch_efetch.calls:
            req = call.request
            params = dict(req.url.params)
            body_params = parse_qs(req.content.decode("utf-8")) if req.content else {}
            id_val = params.get("id") or (body_params.get("id", [None])[0])
            retmax_val = params.get("retmax") or (body_params.get("retmax", [None])[0])
            if id_val is not None:
                assert len(id_val.split(",")) <= 200
            elif retmax_val is not None:
                assert int(retmax_val) <= 200
