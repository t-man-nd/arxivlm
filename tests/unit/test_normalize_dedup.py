"""Spec tests for T-003: metadata normalization and multi-source deduplication/merging."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from arxivlm.core.schemas import AuthorIn, PaperIn


def test_normalize_doi() -> None:
    """normalize_doi strips URL/scheme prefixes, whitespace, trailing punctuation, and lowercases."""
    from arxivlm.pipeline.normalize import normalize_doi

    assert normalize_doi("https://doi.org/10.1162/TACL_a_00357") == "10.1162/tacl_a_00357"
    assert normalize_doi("http://doi.org/10.18653/v1/2023.emnlp-main.495") == "10.18653/v1/2023.emnlp-main.495"
    assert normalize_doi("http://dx.doi.org/10.1038/Nature14539.") == "10.1038/nature14539"
    assert normalize_doi("https://dx.doi.org/10.1000/XYZ123, ") == "10.1000/xyz123"
    assert normalize_doi("  DOI: 10.1162/TACL.a.729; ") == "10.1162/tacl.a.729"
    assert normalize_doi("doi:10.1016/0014-5793(94)00641-5") == "10.1016/0014-5793(94)00641-5"

    assert normalize_doi(None) is None
    assert normalize_doi("") is None
    assert normalize_doi("   ") is None
    assert normalize_doi("https://doi.org/   ") is None
    assert normalize_doi("doi:") is None


def test_strip_arxiv_version() -> None:
    """strip_arxiv_version removes URL/arXiv prefixes and trailing version suffixes for modern and legacy IDs."""
    from arxivlm.pipeline.normalize import strip_arxiv_version

    assert strip_arxiv_version("2401.01234v3") == "2401.01234"
    assert strip_arxiv_version("2401.01234") == "2401.01234"
    assert strip_arxiv_version("http://arxiv.org/abs/2005.11401v4") == "2005.11401"
    assert strip_arxiv_version("https://arxiv.org/abs/2305.06983") == "2305.06983"
    assert strip_arxiv_version("  arXiv:2507.11408v2 ") == "2507.11408"
    assert strip_arxiv_version("hep-th/9901001v2") == "hep-th/9901001"
    assert strip_arxiv_version("https://arxiv.org/abs/math/0309136v12") == "math/0309136"

    assert strip_arxiv_version(None) is None
    assert strip_arxiv_version("") is None
    assert strip_arxiv_version("   ") is None


def test_normalize_title_and_hashes() -> None:
    """normalize_title handles NFKC + Unicode/Vietnamese; title/content hashes return 16-byte SHA-256 digests."""
    from arxivlm.pipeline.normalize import compute_content_hash, compute_title_hash, normalize_title

    t1 = "  Attention Is All You Need: A Survey!  "
    t2 = "attention   is all you need — a survey"
    assert normalize_title(t1) == "attention is all you need a survey"
    assert normalize_title(t2) == "attention is all you need a survey"

    # NFKC compatibility ligatures & fullwidth characters
    assert normalize_title("ＡＩ Unﬁed: Efﬁcient Models!") == "ai unfied efficient models"

    # Vietnamese / Unicode diacritics preserved after NFKC + lowercasing + punctuation removal
    vn_raw = "Ứng dụng   Mô hình Ngôn ngữ Lớn (LLM): Tổng quan!"
    vn_norm = normalize_title(vn_raw)
    assert vn_norm == "ứng dụng mô hình ngôn ngữ lớn llm tổng quan"

    h1 = compute_title_hash(t1)
    h2 = compute_title_hash(t2)
    expected_digest = hashlib.sha256(normalize_title(t1).encode("utf-8")).digest()[:16]
    assert isinstance(h1, bytes)
    assert len(h1) == 16
    assert h1 == expected_digest
    assert h1 == h2

    c1 = compute_content_hash(t1, "Large   language models store factual knowledge.")
    c2 = compute_content_hash(t2, "  large language models   store factual knowledge. ")
    c3 = compute_content_hash(t1, "Completely different abstract content.")
    c_none = compute_content_hash(t1, None)
    c_empty = compute_content_hash(t1, "   ")

    assert isinstance(c1, bytes)
    assert len(c1) == 16
    assert c1 == c2
    assert c1 != c3
    assert c_none == c_empty


def test_strip_jats_html() -> None:
    """strip_jats_html removes JATS/HTML tags and leading Abstract heading, decodes entities, collapses spaces."""
    from arxivlm.pipeline.normalize import strip_jats_html

    jats = (
        "<jats:title>Abstract</jats:title>\n"
        "<jats:p>Male Wistar rats &amp; mice (<jats:italic>n</jats:italic> &lt; 20) "
        "were   studied&#x2013;in vivo.</jats:p>"
    )
    assert strip_jats_html(jats) == "Male Wistar rats & mice (n < 20) were studied\u2013in vivo."

    html_text = "<p>First   paragraph.</p> <p>Second <b>bold</b> &quot;quote&quot;.</p>"
    assert strip_jats_html(html_text) == 'First paragraph. Second bold "quote".'

    assert strip_jats_html(None) is None
    assert strip_jats_html("") is None
    assert strip_jats_html("   ") is None
    assert strip_jats_html("<jats:title>Abstract</jats:title><jats:p>   </jats:p>") is None


def test_rebuild_inverted_index_abstract(fixtures_dir: Path) -> None:
    """rebuild_inverted_index_abstract reconstructs original word sequence from OpenAlex inverted index."""
    from arxivlm.pipeline.normalize import rebuild_inverted_index_abstract

    sample_inv = {
        "Retrieval": [0],
        "augmented": [1],
        "generation": [2, 5],
        "improves": [3],
        "text": [4],
    }
    assert rebuild_inverted_index_abstract(sample_inv) == "Retrieval augmented generation improves text generation"

    oa_payload = json.loads((fixtures_dir / "openalex" / "sample.json").read_text(encoding="utf-8"))
    first_inv = oa_payload["results"][0]["abstract_inverted_index"]
    rebuilt = rebuild_inverted_index_abstract(first_inv)
    assert rebuilt is not None
    assert rebuilt.startswith("Despite the remarkable ability of large language models (LMs)")

    assert rebuild_inverted_index_abstract(None) is None
    assert rebuild_inverted_index_abstract({}) is None


def test_extract_first_author_surname() -> None:
    """extract_first_author_surname handles 'Last, First' and 'First Last' formats for AuthorIn and str."""
    from arxivlm.pipeline.normalize import extract_first_author_surname

    assert extract_first_author_surname(["Vaswani, Ashish", "Shazeer, Noam"]) == "vaswani"
    assert extract_first_author_surname(["Ashish Vaswani", "Noam Shazeer"]) == "vaswani"
    assert extract_first_author_surname([AuthorIn(name="Vaswani, Ashish")]) == "vaswani"
    assert extract_first_author_surname([AuthorIn(name="Patrick S. Lewis")]) == "lewis"
    assert extract_first_author_surname([]) == ""
    assert extract_first_author_surname([AuthorIn(name="   ")]) == ""


def test_dedup_priority_and_fuzzy_title_author_year() -> None:
    """dedup_and_merge matches by doi -> arxiv_id -> pmid -> (title_hash, first_author_surname, year +- 1)."""
    from arxivlm.pipeline.dedup import dedup_and_merge

    assert dedup_and_merge([]) == []

    # 1. DOI match (case/prefix variations, even if titles slightly differ)
    doi_a = PaperIn(
        title="Active Retrieval-Augmented Generation (Preprint)",
        doi="https://doi.org/10.18653/V1/2023.EMNLP-MAIN.495",
        authors=[AuthorIn(name="Zhengbao Jiang")],
        first_published=date(2023, 5, 11),
        date_source="arxiv",
        source="arxiv",
    )
    doi_b = PaperIn(
        title="Active Retrieval Augmented Generation",
        doi="10.18653/v1/2023.emnlp-main.495",
        authors=[AuthorIn(name="Jiang, Zhengbao")],
        first_published=date(2023, 12, 6),
        date_source="crossref",
        source="crossref",
    )
    merged_doi = dedup_and_merge([doi_a, doi_b])
    assert len(merged_doi) == 1
    assert merged_doi[0].doi == "10.18653/v1/2023.emnlp-main.495"

    # 2. arXiv ID match (version stripped)
    arx_a = PaperIn(
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        arxiv_id="http://arxiv.org/abs/2005.11401v4",
        source="arxiv",
    )
    arx_b = PaperIn(
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        arxiv_id="2005.11401",
        s2_id="s2-rag-2020",
        source="semantic_scholar",
    )
    merged_arx = dedup_and_merge([arx_a, arx_b])
    assert len(merged_arx) == 1
    assert merged_arx[0].arxiv_id == "2005.11401"
    assert merged_arx[0].s2_id == "s2-rag-2020"

    # 3. PMID match
    pm_a = PaperIn(title="Clinical RAG Evaluation", pmid="43174381", source="pubmed")
    pm_b = PaperIn(title="Clinical RAG Evaluation", pmid="43174381", openalex_id="W999999", source="openalex")
    merged_pm = dedup_and_merge([pm_a, pm_b])
    assert len(merged_pm) == 1
    assert merged_pm[0].pmid == "43174381"
    assert merged_pm[0].openalex_id == "W999999"

    # 4. Fuzzy fallback: (title_hash, first_author_surname, year +- 1)
    fuzzy_preprint = PaperIn(
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks!",
        authors=[AuthorIn(name="Patrick Lewis"), AuthorIn(name="Ethan Perez")],
        first_published=date(2020, 5, 22),
        date_source="arxiv",
        arxiv_id="2005.11401",
        source="arxiv",
    )
    fuzzy_conf = PaperIn(
        title="retrieval augmented generation for knowledge intensive nlp tasks",
        authors=[AuthorIn(name="Lewis, Patrick"), AuthorIn(name="Perez, Ethan")],
        first_published=date(2021, 1, 15),
        date_source="crossref",
        doi="10.5555/3495724.3496517",
        venue="NeurIPS",
        source="crossref",
    )
    # Outside year +- 1 window -> must NOT merge
    different_year = PaperIn(
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        authors=[AuthorIn(name="Patrick Lewis")],
        first_published=date(2024, 6, 1),
        date_source="openalex",
        openalex_id="W2024DIFF",
        source="openalex",
    )
    # Different first author surname -> must NOT merge
    different_author = PaperIn(
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        authors=[AuthorIn(name="Vaswani, Ashish")],
        first_published=date(2020, 8, 1),
        date_source="semantic_scholar",
        s2_id="S2DIFFAUTH",
        source="semantic_scholar",
    )

    fuzzy_out = dedup_and_merge([fuzzy_preprint, fuzzy_conf, different_year, different_author])
    assert len(fuzzy_out) == 3
    merged_rag = next(p for p in fuzzy_out if p.arxiv_id == "2005.11401")
    assert merged_rag.doi == "10.5555/3495724.3496517"
    assert merged_rag.first_published == date(2020, 5, 22)
    assert merged_rag.date_source == "arxiv"
    assert merged_rag.venue == "NeurIPS"


def test_dedup_transitive_bridge_and_field_merge_rules() -> None:
    """dedup_and_merge bridges 3+ sources transitively and applies min date, abstract, venue, citation rules."""
    from arxivlm.pipeline.dedup import dedup_and_merge

    long_abstract = "Detailed preprint abstract on active retrieval augmented generation. " * 6
    short_abstract = "Short publisher summary."

    # Record 1: arXiv preprint (has arxiv_id, earliest date, longest abstract, no DOI yet)
    p_arxiv = PaperIn(
        title="Active Retrieval Augmented Generation",
        abstract=long_abstract,
        first_published=date(2023, 5, 11),
        date_source="arxiv",
        authors=[AuthorIn(name="Zhengbao Jiang"), AuthorIn(name="Frank F. Xu")],
        arxiv_id="2305.06983v2",
        venue="arXiv preprint",
        citation_count=45,
        source="arxiv",
    )
    # Record 2: OpenAlex bridges arxiv_id <-> doi
    p_openalex = PaperIn(
        title="Active Retrieval Augmented Generation",
        abstract=short_abstract,
        first_published=date(2023, 12, 1),
        date_source="openalex",
        authors=[AuthorIn(name="Zhengbao Jiang", orcid="0000-0002-0315-6727")],
        arxiv_id="2305.06983",
        doi="https://doi.org/10.18653/v1/2023.emnlp-main.495",
        openalex_id="W4389519118",
        venue="EMNLP (OpenAlex)",
        citation_count=2049,
        source="openalex",
    )
    # Record 3: Crossref has only DOI + authoritative journal/proceedings venue
    p_crossref = PaperIn(
        title="Active Retrieval Augmented Generation",
        abstract=None,
        first_published=date(2023, 12, 10),
        date_source="crossref",
        authors=[AuthorIn(name="Jiang, Zhengbao")],
        doi="10.18653/v1/2023.emnlp-main.495",
        venue="Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing",
        citation_count=1980,
        source="crossref",
    )
    # Record 4: Semantic Scholar bridges DOI <-> s2_id & pmid, highest citation count
    p_s2 = PaperIn(
        title="Active Retrieval Augmented Generation",
        abstract=short_abstract,
        first_published=date(2023, 12, 6),
        date_source="semantic_scholar",
        authors=[AuthorIn(name="Zhengbao Jiang")],
        doi="10.18653/v1/2023.emnlp-main.495",
        s2_id="s2-emnlp-495",
        pmid="38111222",
        venue="EMNLP",
        citation_count=2150,
        source="semantic_scholar",
    )

    # Order intentionally puts Crossref (DOI-only) and arXiv (arxiv_id-only) BEFORE the OpenAlex bridge
    results = dedup_and_merge([p_crossref, p_arxiv, p_s2, p_openalex])
    assert len(results) == 1
    merged = results[0]

    assert merged.first_published == date(2023, 5, 11)
    assert merged.date_source == "arxiv"
    assert merged.abstract == long_abstract.strip() or merged.abstract == long_abstract
    assert merged.venue == "Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing"
    assert merged.citation_count == 2150
    assert merged.doi == "10.18653/v1/2023.emnlp-main.495"
    assert merged.arxiv_id == "2305.06983"
    assert merged.pmid == "38111222"
    assert merged.openalex_id == "W4389519118"
    assert merged.s2_id == "s2-emnlp-495"
    assert isinstance(merged.source, str) and merged.source != "unknown"


def test_dedup_abstract_tiebreak_and_venue_hierarchy() -> None:
    """Equal-length abstract tie prefers arxiv/pubmed; venue priority crossref > openalex > s2 > pubmed > arxiv."""
    from arxivlm.pipeline.dedup import dedup_and_merge

    same_len_oa = "A" * 80
    same_len_pm = "B" * 80

    rec_oa = PaperIn(
        title="Biomedical Retrieval Study",
        doi="10.1000/biomed.1",
        abstract=same_len_oa,
        venue="OpenAlex Journal Name",
        source="openalex",
    )
    rec_pm = PaperIn(
        title="Biomedical Retrieval Study",
        doi="10.1000/biomed.1",
        pmid="40000001",
        abstract=same_len_pm,
        venue="PubMed Journal Name",
        source="pubmed",
    )
    merged_oa_pm = dedup_and_merge([rec_oa, rec_pm])
    assert len(merged_oa_pm) == 1
    assert merged_oa_pm[0].abstract == same_len_pm
    assert merged_oa_pm[0].venue == "OpenAlex Journal Name"

    # semantic_scholar > pubmed > arxiv for venue; arxiv preferred on equal-length abstract tie
    same_len_s2 = "C" * 80
    same_len_ax = "D" * 80
    rec_ax = PaperIn(
        title="Neural Search Architecture",
        doi="10.1000/neural.2",
        abstract=same_len_ax,
        venue="arXiv journal_ref 2024",
        source="arxiv",
    )
    rec_pm2 = PaperIn(
        title="Neural Search Architecture",
        doi="10.1000/neural.2",
        venue="PubMed Indexed Venue",
        source="pubmed",
    )
    rec_s2 = PaperIn(
        title="Neural Search Architecture",
        doi="10.1000/neural.2",
        abstract=same_len_s2,
        venue="Semantic Scholar Conference Venue",
        source="semantic_scholar",
    )
    merged_s2 = dedup_and_merge([rec_ax, rec_pm2, rec_s2])
    assert len(merged_s2) == 1
    assert merged_s2[0].venue == "Semantic Scholar Conference Venue"
    assert merged_s2[0].abstract == same_len_ax


def test_normalize_adversarial_edge_cases() -> None:
    """Edge cases: unmatched parens in DOI, PDF arXiv URLs, degenerate inverted index, and author suffixes."""
    from arxivlm.pipeline.normalize import (
        extract_first_author_surname,
        normalize_doi,
        rebuild_inverted_index_abstract,
        strip_arxiv_version,
    )

    # Unmatched closing parenthesis from markdown links, while balanced SICI parens remain intact
    assert normalize_doi("https://doi.org/10.1000/xyz123).") == "10.1000/xyz123"
    assert normalize_doi("<urn:doi:10.1016/0014-5793(92)80911-Y>") == "10.1016/0014-5793(92)80911-y"

    # arXiv PDF URLs with version and .pdf extension
    assert strip_arxiv_version("https://arxiv.org/pdf/2401.01234v2.pdf") == "2401.01234"
    assert strip_arxiv_version("https://export.arxiv.org/pdf/hep-th/9901001v1.pdf") == "hep-th/9901001"

    # Degenerate inverted index with empty tokens, empty position lists, or negative positions
    assert rebuild_inverted_index_abstract({"": [0], "ignored": [], "bad": [-1]}) is None

    # Generational suffixes and Unicode diacritics in author names
    assert extract_first_author_surname(["John R. Smith Jr."]) == "smith"
    assert extract_first_author_surname([AuthorIn(name="William H. Gates III")]) == "gates"
    assert extract_first_author_surname([AuthorIn(name="Küttler, Heinrich")]) == "küttler"


def test_dedup_non_merge_guards_and_author_orcid_enrichment() -> None:
    """Dedup must NOT merge different surnames, years > 1 apart, or missing year/author; merges ORCIDs cleanly."""
    from arxivlm.pipeline.dedup import dedup_and_merge

    # Identical title + year, different first-author surname -> separate papers
    p1 = PaperIn(
        title="A Survey of Retrieval-Augmented Generation",
        authors=[AuthorIn(name="Gao, Yunfan")],
        first_published=date(2023, 12, 18),
        source="arxiv",
    )
    p2 = PaperIn(
        title="A Survey of Retrieval-Augmented Generation",
        authors=[AuthorIn(name="Zhao, Penghao")],
        first_published=date(2024, 2, 29),
        source="arxiv",
    )
    # Identical title + surname, 2 years apart (|2021 - 2023| = 2 > 1) -> separate papers
    p3 = PaperIn(
        title="A Survey of Retrieval-Augmented Generation",
        authors=[AuthorIn(name="Yunfan Gao")],
        first_published=date(2021, 12, 18),
        source="openalex",
    )
    # Identical generic title, missing authors or missing date -> must NOT fuzzy-merge
    p_no_author_a = PaperIn(title="Editorial Introduction", first_published=date(2024, 1, 1), source="unknown")
    p_no_author_b = PaperIn(title="Editorial Introduction", first_published=date(2024, 1, 2), source=" , unknown ")
    p_no_year = PaperIn(
        title="A Survey of Retrieval-Augmented Generation",
        authors=[AuthorIn(name="Yunfan Gao")],
        first_published=None,
        source="semantic_scholar",
    )

    out = dedup_and_merge([p1, p2, p3, p_no_author_a, p_no_author_b, p_no_year])
    assert len(out) == 6

    # Equal min date tie-breaker prefers arxiv date_source; ORCID enriched onto fuller author list
    with_full_authors = PaperIn(
        title="Joint Biomedical RAG",
        doi="10.1000/joint.2024",
        first_published=date(2024, 5, 10),
        date_source="semantic_scholar",
        authors=[AuthorIn(name="Alice Chen"), AuthorIn(name="   "), AuthorIn(name="Bob Patel")],
        source="semantic_scholar",
    )
    with_orcid_and_tie_date = PaperIn(
        title="Joint Biomedical RAG",
        doi="10.1000/joint.2024",
        first_published=date(2024, 5, 10),
        date_source="arxiv",
        authors=[AuthorIn(name="Chen, Alice", orcid="0000-0001-2345-6789")],
        source="arxiv",
    )
    merged = dedup_and_merge([with_full_authors, with_orcid_and_tie_date])
    assert len(merged) == 1
    assert merged[0].date_source == "arxiv"
    assert len(merged[0].authors) == 2
    assert merged[0].authors[0].name == "Alice Chen"
    assert merged[0].authors[0].orcid == "0000-0001-2345-6789"
