"""Spec & unit tests for T-007: S1 Recall Benchmark Suite (~20 Queries) & Regression Gate."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from arxivlm.api.main import create_app
from arxivlm.core.schemas import PaperIn
from arxivlm.eval.benchmark import (
    check_regression,
    evaluate_recall_benchmark,
    get_recall_report,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from arxivlm.pipeline.dedup import dedup_and_merge
from arxivlm.pipeline.embed import DeterministicHashEmbedder
from arxivlm.pipeline.normalize import normalize_doi, strip_arxiv_version
from arxivlm.pipeline.planner import build_fallback_plan


def _collect_canonical_keys(papers: list[PaperIn]) -> set[str]:
    """Collect canonical DOI and versionless arXiv ID lookup forms (both bare and prefixed)."""
    keys: set[str] = set()
    for paper in papers:
        norm_doi = normalize_doi(paper.doi)
        if norm_doi:
            keys.add(norm_doi)
            keys.add(f"doi:{norm_doi}")
        norm_arxiv = strip_arxiv_version(paper.arxiv_id)
        if norm_arxiv:
            keys.add(norm_arxiv.lower())
            keys.add(f"arxiv:{norm_arxiv.lower()}")
            keys.add(norm_arxiv)
            keys.add(f"arxiv:{norm_arxiv}")
    return keys


class TestRankingMetricsMath:
    """Exact analytical verification of Recall@K, Precision@K, MRR, and nDCG@K helpers."""

    def test_perfect_ranking_returns_one(self) -> None:
        targets = {"p1", "p2", "p3"}
        ranked = ["p1", "p2", "p3", "d1", "d2", "d3", "d4", "d5", "d6", "d7"]

        assert recall_at_k(ranked, targets, k=3) == pytest.approx(1.0)
        assert recall_at_k(ranked, targets, k=10) == pytest.approx(1.0)
        assert recall_at_k(ranked, targets, k=20) == pytest.approx(1.0)
        assert precision_at_k(ranked, targets, k=3) == pytest.approx(1.0)
        assert precision_at_k(ranked, targets, k=10) == pytest.approx(0.3)
        assert reciprocal_rank(ranked, targets) == pytest.approx(1.0)
        assert ndcg_at_k(ranked, targets, k=3) == pytest.approx(1.0)
        assert ndcg_at_k(ranked, targets, k=10) == pytest.approx(1.0)
        assert ndcg_at_k(ranked, targets, k=20) == pytest.approx(1.0)

    def test_empty_inputs_and_non_positive_k_return_zero(self) -> None:
        targets = {"p1", "p2"}
        ranked = ["p1", "d1", "p2"]

        assert recall_at_k([], targets, k=10) == 0.0
        assert precision_at_k([], targets, k=10) == 0.0
        assert reciprocal_rank([], targets) == 0.0
        assert ndcg_at_k([], targets, k=10) == 0.0

        assert recall_at_k(ranked, set(), k=10) == 0.0
        assert precision_at_k(ranked, set(), k=10) == 0.0
        assert reciprocal_rank(ranked, set()) == 0.0
        assert ndcg_at_k(ranked, set(), k=10) == 0.0

        assert recall_at_k(ranked, targets, k=0) == 0.0
        assert precision_at_k(ranked, targets, k=0) == 0.0
        assert ndcg_at_k(ranked, targets, k=0) == 0.0

    def test_analytical_dcg_idcg_for_hits_at_rank_2_and_4(self) -> None:
        # 1-indexed ranks: rank 2 -> index 1 ("t1"), rank 4 -> index 3 ("t2")
        ranked = ["d1", "t1", "d2", "t2", "d3", "d4", "d5", "d6", "d7", "d8"]
        two_targets = {"t1", "t2"}

        expected_dcg = (1.0 / math.log2(2 + 1)) + (1.0 / math.log2(4 + 1))
        expected_idcg_two = (1.0 / math.log2(1 + 1)) + (1.0 / math.log2(2 + 1))

        assert recall_at_k(ranked, two_targets, k=10) == pytest.approx(1.0)
        assert precision_at_k(ranked, two_targets, k=10) == pytest.approx(0.2)
        assert reciprocal_rank(ranked, two_targets) == pytest.approx(0.5)
        assert ndcg_at_k(ranked, two_targets, k=10) == pytest.approx(expected_dcg / expected_idcg_two)
        assert ndcg_at_k(ranked, two_targets, k=20) == pytest.approx(expected_dcg / expected_idcg_two)

        # With 3 targets where the 3rd target is missed completely, IDCG has 3 ideal slots
        three_targets = {"t1", "t2", "t3"}
        expected_idcg_three = expected_idcg_two + (1.0 / math.log2(3 + 1))
        assert recall_at_k(ranked, three_targets, k=10) == pytest.approx(2.0 / 3.0)
        assert ndcg_at_k(ranked, three_targets, k=10) == pytest.approx(expected_dcg / expected_idcg_three)

    def test_k10_vs_k20_cutoff_boundary(self) -> None:
        # Hits at ranks 2, 4, and 15 (0-based indices 1, 3, 14)
        ranked = [f"d{i}" for i in range(25)]
        ranked[1] = "t1"
        ranked[3] = "t2"
        ranked[14] = "t3"
        targets = {"t1", "t2", "t3"}

        assert recall_at_k(ranked, targets, k=10) == pytest.approx(2.0 / 3.0)
        assert recall_at_k(ranked, targets, k=20) == pytest.approx(1.0)
        assert precision_at_k(ranked, targets, k=10) == pytest.approx(2.0 / 10.0)
        assert precision_at_k(ranked, targets, k=20) == pytest.approx(3.0 / 20.0)

        dcg_10 = (1.0 / math.log2(3)) + (1.0 / math.log2(5))
        dcg_20 = dcg_10 + (1.0 / math.log2(16))
        idcg_3 = 1.0 + (1.0 / math.log2(3)) + (1.0 / math.log2(4))

        assert ndcg_at_k(ranked, targets, k=10) == pytest.approx(dcg_10 / idcg_3)
        assert ndcg_at_k(ranked, targets, k=20) == pytest.approx(dcg_20 / idcg_3)

    def test_duplicate_ranked_ids_and_negative_k_and_all_misses(self) -> None:
        targets = {"t1", "t2"}
        # Duplicate "t1" at ranks 1, 2, 3 must only be credited once; "t2" appears at rank 5
        dup_ranked = ["t1", "t1", "t1", "d1", "t2"]

        assert recall_at_k(dup_ranked, targets, k=4) == pytest.approx(0.5)
        assert precision_at_k(dup_ranked, targets, k=4) == pytest.approx(0.25)
        idcg_two = 1.0 + (1.0 / math.log2(3))
        assert ndcg_at_k(dup_ranked, targets, k=4) == pytest.approx(1.0 / idcg_two)

        # At k=5, "t2" at rank 5 contributes 1/log2(6)
        expected_dcg_5 = 1.0 + (1.0 / math.log2(6))
        assert recall_at_k(dup_ranked, targets, k=5) == pytest.approx(1.0)
        assert ndcg_at_k(dup_ranked, targets, k=5) == pytest.approx(expected_dcg_5 / idcg_two)

        # Negative k and complete misses return 0.0
        assert recall_at_k(dup_ranked, targets, k=-3) == 0.0
        assert precision_at_k(dup_ranked, targets, k=-3) == 0.0
        assert ndcg_at_k(dup_ranked, targets, k=-3) == 0.0
        assert reciprocal_rank(["d1", "d2", "d3"], targets) == 0.0


class TestBenchmarkSuiteStructure:
    """Validate benchmarks/recall_queries.json and benchmarks/baseline.json schema and diversity."""

    def test_recall_queries_json_structure_multilingual_and_corpus(self, repo_root: Path) -> None:
        queries_path = repo_root / "benchmarks" / "recall_queries.json"
        assert queries_path.is_file()
        doc = json.loads(queries_path.read_text(encoding="utf-8"))

        assert isinstance(doc, dict)
        queries = doc.get("queries")
        corpus = doc.get("corpus")
        assert isinstance(queries, list)
        assert isinstance(corpus, list)
        assert len(queries) >= 20
        assert len(corpus) >= 60

        raw_papers = [PaperIn.model_validate(item) for item in corpus]
        has_versioned_arxiv = any(
            p.arxiv_id is not None and strip_arxiv_version(p.arxiv_id) != p.arxiv_id.strip() for p in raw_papers
        )
        has_prefixed_or_unnormalized_doi = any(
            p.doi is not None and normalize_doi(p.doi) != p.doi.strip() for p in raw_papers
        )
        assert has_versioned_arxiv, "Corpus must include versioned/URL arXiv ID variants to exercise normalization"
        assert has_prefixed_or_unnormalized_doi, "Corpus must include DOI URL/case variants to exercise dedup"

        deduped_papers = dedup_and_merge(raw_papers)
        assert len(deduped_papers) < len(raw_papers), "Corpus must include cross-source duplicate records"

        canonical_keys = _collect_canonical_keys(deduped_papers)

        seen_ids: set[str] = set()
        vi_queries: list[str] = []
        en_queries: list[str] = []
        all_referenced_keys: set[str] = set()

        for entry in queries:
            assert isinstance(entry, dict)
            qid = entry.get("id")
            qtext = entry.get("query")
            rel_keys = entry.get("relevant_keys")

            assert isinstance(qid, str) and qid.strip()
            assert qid not in seen_ids
            seen_ids.add(qid)

            assert isinstance(qtext, str) and qtext.strip()
            assert isinstance(rel_keys, list) and len(rel_keys) >= 2

            for rk in rel_keys:
                assert isinstance(rk, str) and rk.strip()
                norm_rk = rk.strip().lower()
                assert rk.strip() in canonical_keys or norm_rk in canonical_keys, (
                    f"Query {qid} relevant_key {rk!r} does not match any canonical DOI or arXiv ID after dedup"
                )
                all_referenced_keys.add(norm_rk)

            plan = build_fallback_plan(qtext)
            if plan.language == "vi":
                vi_queries.append(qtext)
            else:
                en_queries.append(qtext)

        assert len(vi_queries) >= 4, f"Expected >= 4 Vietnamese queries, got {len(vi_queries)}"
        assert len(en_queries) >= 16, f"Expected >= 16 English queries, got {len(en_queries)}"

        vi_joined = " | ".join(q.lower() for q in vi_queries)
        assert "học máy" in vi_joined
        assert any(term in vi_joined for term in ("truy xuất tăng cường sinh", "rag"))
        assert "học sâu" in vi_joined
        assert any(term in vi_joined for term in ("hỏi đáp y tế", "y tế", "y sinh", "lâm sàng"))

        # Verify corpus also contains hard distractor papers that are not targets of any query
        distractor_count = 0
        for paper in deduped_papers:
            paper_keys = _collect_canonical_keys([paper])
            if not any(k.lower() in all_referenced_keys for k in paper_keys):
                distractor_count += 1
        assert distractor_count >= 5, "Corpus must include hard distractor papers not targeted by any query"

    def test_baseline_json_is_established(self, repo_root: Path) -> None:
        baseline_path = repo_root / "benchmarks" / "baseline.json"
        assert baseline_path.is_file()
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

        assert baseline.get("status") != "placeholder"
        assert baseline.get("tolerance") == pytest.approx(0.005)
        metrics = baseline.get("metrics")
        assert isinstance(metrics, dict)
        for key in ("recall_at_10", "recall_at_20", "mrr", "ndcg_at_10"):
            assert key in metrics
            assert isinstance(metrics[key], float | int)
            assert metrics[key] >= 0.80


class TestRecallEvaluatorAndRegressionGate:
    """Test end-to-end offline benchmark evaluation, regression gate logic, CLI script, and API endpoint."""

    def test_evaluate_recall_benchmark_meets_quality_bars(self, repo_root: Path) -> None:
        queries_path = repo_root / "benchmarks" / "recall_queries.json"
        result = evaluate_recall_benchmark(
            queries_path=queries_path,
            embedder=DeterministicHashEmbedder(dim=384),
        )

        assert isinstance(result, dict)
        metrics = result["metrics"]
        assert metrics["recall_at_10"] >= 0.85
        assert metrics["recall_at_20"] >= 0.90
        assert metrics["mrr"] >= 0.80
        assert metrics["ndcg_at_10"] >= 0.80
        assert 0.0 < metrics["precision_at_10"] <= 1.0

        per_query = result.get("queries") or result.get("per_query") or result.get("results")
        assert isinstance(per_query, list)
        assert len(per_query) >= 20

        # Macro averages must equal arithmetic mean of per-query metrics
        mean_r10 = sum(item["recall_at_10"] for item in per_query) / len(per_query)
        mean_r20 = sum(item["recall_at_20"] for item in per_query) / len(per_query)
        mean_p10 = sum(item["precision_at_10"] for item in per_query) / len(per_query)
        mean_ndcg10 = sum(item["ndcg_at_10"] for item in per_query) / len(per_query)
        mean_mrr = sum(item.get("mrr", item.get("reciprocal_rank", 0.0)) for item in per_query) / len(per_query)

        assert metrics["recall_at_10"] == pytest.approx(mean_r10, abs=1e-6)
        assert metrics["recall_at_20"] == pytest.approx(mean_r20, abs=1e-6)
        assert metrics["precision_at_10"] == pytest.approx(mean_p10, abs=1e-6)
        assert metrics["mrr"] == pytest.approx(mean_mrr, abs=1e-6)
        assert metrics["ndcg_at_10"] == pytest.approx(mean_ndcg10, abs=1e-6)

    def test_evaluate_recall_benchmark_custom_mini_suite(self, tmp_path: Path) -> None:
        mini_suite: dict[str, Any] = {
            "version": 1,
            "queries": [
                {
                    "id": "q-rag",
                    "query": "Retrieval augmented generation for knowledge intensive NLP tasks",
                    "relevant_keys": ["10.48550/arxiv.2005.11401", "2312.10997"],
                }
            ],
            "corpus": [
                {
                    "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                    "abstract": (
                        "We explore retrieval-augmented generation (RAG) models "
                        "combining parametric and non-parametric memory."
                    ),
                    "authors": [{"name": "Patrick Lewis"}],
                    "doi": "https://doi.org/10.48550/arXiv.2005.11401",
                    "arxiv_id": "2005.11401v1",
                    "source": "arxiv",
                },
                {
                    "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                    "abstract": "RAG models for knowledge-intensive NLP.",
                    "authors": [{"name": "Lewis, Patrick"}],
                    "doi": "10.48550/arxiv.2005.11401",
                    "source": "crossref",
                },
                {
                    "title": "Retrieval-Augmented Generation for Large Language Models: A Survey",
                    "abstract": (
                        "Comprehensive survey of retrieval augmented generation "
                        "architectures for large language models."
                    ),
                    "authors": [{"name": "Yunfan Gao"}],
                    "arxiv_id": "arXiv:2312.10997v2",
                    "source": "arxiv",
                },
                {
                    "title": "Quantum Lattice Gauge Theory in Two Dimensions",
                    "abstract": "Hamiltonian formulation of non-abelian lattice gauge fields.",
                    "authors": [{"name": "Alice Smith"}],
                    "doi": "10.1103/physrevd.99.014501",
                    "source": "crossref",
                },
            ],
        }
        mini_path = tmp_path / "mini_queries.json"
        mini_path.write_text(json.dumps(mini_suite), encoding="utf-8")

        report = evaluate_recall_benchmark(
            queries_path=mini_path,
            embedder=DeterministicHashEmbedder(dim=128),
        )
        assert report["metrics"]["recall_at_10"] == pytest.approx(1.0)
        assert report["metrics"]["mrr"] == pytest.approx(1.0)
        assert report["metrics"]["ndcg_at_10"] == pytest.approx(1.0)
        # Ensure dedup collapsed the 2 duplicate RAG records into 3 unique corpus papers
        if "corpus_size" in report:
            assert report["corpus_size"] == 3

    def test_check_regression_tolerance_boundaries(self) -> None:
        baseline = {
            "recall_at_10": 0.900,
            "recall_at_20": 0.950,
            "mrr": 0.880,
            "ndcg_at_10": 0.870,
        }

        # Within 0.005 tolerance -> passes
        within_tol = {
            "recall_at_10": 0.896,
            "recall_at_20": 0.946,
            "mrr": 0.876,
            "ndcg_at_10": 0.866,
        }
        passed, reasons = check_regression(within_tol, baseline, tolerance=0.005)
        assert passed is True
        assert reasons == []

        # Exceeds 0.005 drop on each gated metric individually -> fails with reason mentioning metric
        for gated_key in ("recall_at_10", "recall_at_20", "mrr", "ndcg_at_10"):
            degraded = dict(baseline)
            degraded[gated_key] = baseline[gated_key] - 0.006
            passed_deg, reasons_deg = check_regression(degraded, baseline, tolerance=0.005)
            assert passed_deg is False
            assert len(reasons_deg) >= 1
            assert any(gated_key in r for r in reasons_deg)

    def test_get_recall_report_and_fastapi_endpoint(self, repo_root: Path) -> None:
        baseline_path = repo_root / "benchmarks" / "baseline.json"
        queries_path = repo_root / "benchmarks" / "recall_queries.json"

        report = get_recall_report(baseline_path=baseline_path, queries_path=queries_path)
        assert isinstance(report, dict)
        assert report["metrics"]["recall_at_10"] >= 0.85
        assert report["metrics"]["recall_at_20"] >= 0.90
        assert report["metrics"]["mrr"] >= 0.80
        assert report["metrics"]["ndcg_at_10"] >= 0.80
        assert "baseline" in report

    @pytest.mark.asyncio
    async def test_get_eval_recall_http_endpoint(self) -> None:
        app = create_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/eval/recall")

        assert resp.status_code == 200
        payload = resp.json()
        assert payload.get("status") != "placeholder"
        assert "metrics" in payload
        assert payload["metrics"]["recall_at_10"] >= 0.85
        assert payload["metrics"]["recall_at_20"] >= 0.90
        assert payload["metrics"]["mrr"] >= 0.80
        assert payload["metrics"]["ndcg_at_10"] >= 0.80
        assert "baseline" in payload

    def test_check_recall_cli_passes_shipped_baseline_and_fails_strict_baseline(
        self,
        repo_root: Path,
        tmp_path: Path,
    ) -> None:
        script_path = repo_root / "scripts" / "check_recall.py"

        ok_proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ok_proc.returncode == 0, f"check_recall.py failed: {ok_proc.stderr}\n{ok_proc.stdout}"
        assert "placeholder" not in ok_proc.stdout.lower()

        current = evaluate_recall_benchmark(queries_path=repo_root / "benchmarks" / "recall_queries.json")
        cur_metrics = current["metrics"]
        strict_baseline = {
            "version": 1,
            "status": "active",
            "tolerance": 0.005,
            "metrics": {
                "recall_at_10": cur_metrics["recall_at_10"] + 0.05,
                "recall_at_20": cur_metrics["recall_at_20"] + 0.05,
                "mrr": cur_metrics["mrr"] + 0.05,
                "ndcg_at_10": cur_metrics["ndcg_at_10"] + 0.05,
            },
        }
        strict_path = tmp_path / "strict_baseline.json"
        strict_path.write_text(json.dumps(strict_baseline), encoding="utf-8")

        fail_proc = subprocess.run(
            [sys.executable, str(script_path), "--baseline", str(strict_path)],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert fail_proc.returncode == 1

    def test_check_regression_negative_custom_tolerance_nested_and_missing_metric(self) -> None:
        nested_baseline = {
            "metrics": {
                "recall_at_10": 0.900,
                "recall_at_20": 0.950,
                "mrr": 0.880,
                "ndcg_at_10": 0.870,
            }
        }
        # Negative tolerance clamps to 0.0: any drop > 0 fails, while >= baseline passes
        tiny_drop = {
            "metrics": {
                "recall_at_10": 0.8995,
                "recall_at_20": 0.950,
                "mrr": 0.880,
                "ndcg_at_10": 0.870,
            }
        }
        passed_neg, reasons_neg = check_regression(tiny_drop, nested_baseline, tolerance=-0.02)
        assert passed_neg is False
        assert any("recall_at_10" in r for r in reasons_neg)

        improved = {
            "metrics": {
                "recall_at_10": 0.905,
                "recall_at_20": 0.955,
                "mrr": 0.880,
                "ndcg_at_10": 0.870,
            }
        }
        passed_imp, reasons_imp = check_regression(improved, nested_baseline, tolerance=-0.02)
        assert passed_imp is True
        assert reasons_imp == []

        # Custom wider tolerance (0.05) permits a 0.03 drop
        wider_drop = {
            "recall_at_10": 0.870,
            "recall_at_20": 0.925,
            "mrr": 0.855,
            "ndcg_at_10": 0.845,
        }
        passed_wide, reasons_wide = check_regression(wider_drop, nested_baseline, tolerance=0.05)
        assert passed_wide is True
        assert reasons_wide == []

        # Missing gated metric in current_metrics fails cleanly
        incomplete_current = {"recall_at_10": 0.910, "recall_at_20": 0.960, "mrr": 0.890}
        passed_inc, reasons_inc = check_regression(incomplete_current, nested_baseline, tolerance=0.005)
        assert passed_inc is False
        assert any("ndcg_at_10" in r and "missing" in r for r in reasons_inc)

    def test_get_recall_report_missing_and_placeholder_baseline_handling(self, tmp_path: Path) -> None:
        mini_queries = tmp_path / "queries.json"
        mini_queries.write_text(
            json.dumps(
                {
                    "version": 1,
                    "queries": [
                        {
                            "id": "q1",
                            "query": "xu huong nghien cuu hoc may",
                            "relevant_keys": ["pmid:12345678", "title:modern machine learning research trends"],
                        }
                    ],
                    "corpus": [
                        {
                            "title": "Modern Machine Learning Research Trends",
                            "abstract": None,
                            "authors": [{"name": "Nguyen, Minh"}],
                            "source": "openalex",
                        },
                        {
                            "title": "Clinical Machine Learning Survey and Research Applications",
                            "abstract": "Survey of machine learning research trends in biomedical informatics.",
                            "pmid": "https://pubmed.ncbi.nlm.nih.gov/12345678/",
                            "authors": [{"name": "Tran, Lan"}],
                            "source": "pubmed",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

        # Missing baseline file -> status='regression', passed=False, baseline.status='missing'
        missing_baseline_path = tmp_path / "does_not_exist.json"
        missing_report = get_recall_report(
            baseline_path=missing_baseline_path,
            queries_path=mini_queries,
            embedder=DeterministicHashEmbedder(dim=64),
        )
        assert missing_report["passed"] is False
        assert missing_report["status"] == "regression"
        assert missing_report["baseline"]["status"] == "missing"
        assert any("missing" in r for r in missing_report["regressions"])

        # Placeholder baseline file -> passed=False, mentions 'placeholder'
        placeholder_path = tmp_path / "placeholder_baseline.json"
        placeholder_path.write_text(
            json.dumps({"version": 1, "status": "placeholder", "tolerance": 0.01, "metrics": {}}),
            encoding="utf-8",
        )
        placeholder_report = get_recall_report(
            baseline_path=placeholder_path,
            queries_path=mini_queries,
            embedder=DeterministicHashEmbedder(dim=64),
        )
        assert placeholder_report["passed"] is False
        assert any("placeholder" in r for r in placeholder_report["regressions"])

    def test_evaluate_recall_benchmark_empty_filters_and_invalid_json_edges(self, tmp_path: Path) -> None:
        # Empty queries & corpus returns zeroed macro metrics safely
        empty_path = tmp_path / "empty.json"
        empty_path.write_text(json.dumps({"version": 1, "queries": [], "corpus": []}), encoding="utf-8")
        empty_res = evaluate_recall_benchmark(
            queries_path=empty_path,
            embedder=DeterministicHashEmbedder(dim=64),
        )
        assert empty_res["query_count"] == 0
        assert empty_res["corpus_size"] == 0
        assert empty_res["metrics"]["recall_at_10"] == 0.0
        assert empty_res["metrics"]["ndcg_at_10"] == 0.0

        # Year filters and unresolved relevant_keys handled deterministically
        filtered_path = tmp_path / "filtered.json"
        filtered_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "queries": [
                        {
                            "id": "q-year",
                            "query": "graph neural networks survey",
                            "filters": {"year_from": 2022, "year_to": 2024},
                            "relevant_keys": ["arxiv:2301.00001v2", "10.9999/nonexistent"],
                        }
                    ],
                    "corpus": [
                        {
                            "title": "Graph Neural Networks Survey",
                            "abstract": "Recent overview of graph neural networks.",
                            "first_published": "2023-05-10",
                            "arxiv_id": "2301.00001v1",
                            "source": "arxiv",
                        },
                        {
                            "title": "Graph Neural Networks Survey",
                            "abstract": "Older 2019 overview of graph neural networks.",
                            "first_published": "2019-03-01",
                            "arxiv_id": "1901.00009",
                            "source": "arxiv",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        filtered_res = evaluate_recall_benchmark(
            queries_path=filtered_path,
            embedder=DeterministicHashEmbedder(dim=64),
        )
        assert filtered_res["metrics"]["recall_at_10"] == pytest.approx(0.5)
        assert filtered_res["queries"][0]["top_ranked"] == ["2301.00001"]

        # Malformed benchmark documents raise ValueError
        bad_root = tmp_path / "bad_root.json"
        bad_root.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
        with pytest.raises(ValueError, match="Expected JSON object"):
            evaluate_recall_benchmark(queries_path=bad_root)

        bad_fields = tmp_path / "bad_fields.json"
        bad_fields.write_text(json.dumps({"queries": "not-a-list", "corpus": []}), encoding="utf-8")
        with pytest.raises(ValueError, match="must contain 'queries' and 'corpus' lists"):
            evaluate_recall_benchmark(queries_path=bad_fields)
