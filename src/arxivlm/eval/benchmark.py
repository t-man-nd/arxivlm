"""S1 offline Recall@K, Precision@K, MRR, and nDCG@K benchmark evaluator and regression gate."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import PaperIn, QueryFilters, QueryPlan
from arxivlm.pipeline.dedup import dedup_and_merge
from arxivlm.pipeline.embed import DeterministicHashEmbedder, Embedder, format_paper_text
from arxivlm.pipeline.normalize import normalize_doi, normalize_title, strip_arxiv_version
from arxivlm.pipeline.planner import build_fallback_plan

logger = get_logger(__name__)

GATED_METRICS: tuple[str, ...] = (
    "recall_at_10",
    "recall_at_20",
    "mrr",
    "ndcg_at_10",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PMID_CLEAN_RE = re.compile(r"^(?:https?://pubmed\.ncbi\.nlm\.nih\.gov/|pmid:\s*)", flags=re.IGNORECASE)

_LEX_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "between",
        "by",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "through",
        "to",
        "using",
        "via",
        "what",
        "which",
        "with",
    }
)

_META_QUERY_TERMS = frozenset(
    {
        "advances",
        "applications",
        "approaches",
        "comprehensive",
        "current",
        "literature",
        "methods",
        "modern",
        "overview",
        "perspectives",
        "recent",
        "research",
        "review",
        "state",
        "survey",
        "systematic",
        "techniques",
        "trends",
    }
)


def _locate_default_benchmarks_dir() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / "benchmarks"
        if candidate.is_dir():
            return candidate
    return Path.cwd() / "benchmarks"


def recall_at_k(ranked: Sequence[str], targets: AbstractSet[str], k: int = 10) -> float:
    """Compute exact Recall@K over binary relevance targets."""
    if k <= 0 or not ranked or not targets:
        return 0.0
    seen_hits = {item for item in ranked[:k] if item in targets}
    return float(len(seen_hits)) / float(len(targets))


def precision_at_k(ranked: Sequence[str], targets: AbstractSet[str], k: int = 10) -> float:
    """Compute exact Precision@K over binary relevance targets."""
    if k <= 0 or not ranked or not targets:
        return 0.0
    seen_hits = {item for item in ranked[:k] if item in targets}
    return float(len(seen_hits)) / float(k)


def reciprocal_rank(ranked: Sequence[str], targets: AbstractSet[str]) -> float:
    """Compute reciprocal rank (1 / first_hit_rank) over binary relevance targets."""
    if not ranked or not targets:
        return 0.0
    for rank_idx, item in enumerate(ranked, start=1):
        if item in targets:
            return 1.0 / float(rank_idx)
    return 0.0


def ndcg_at_k(ranked: Sequence[str], targets: AbstractSet[str], k: int = 10) -> float:
    """Compute binary Normalized Discounted Cumulative Gain (nDCG@K)."""
    if k <= 0 or not ranked or not targets:
        return 0.0

    dcg = 0.0
    seen_hits: set[str] = set()
    for rank_idx, item in enumerate(ranked[:k], start=1):
        if item in targets and item not in seen_hits:
            seen_hits.add(item)
            dcg += 1.0 / math.log2(rank_idx + 1)

    ideal_count = min(len(targets), k)
    if ideal_count <= 0:
        return 0.0
    idcg = sum(1.0 / math.log2(rank_idx + 1) for rank_idx in range(1, ideal_count + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _light_stem(token: str) -> str:
    if len(token) >= 6 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) >= 7 and token.endswith("ing"):
        return token[:-3]
    if len(token) >= 6 and token.endswith("ed"):
        return token[:-2]
    if len(token) >= 5 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _extract_weighted_terms(text: str, scale: float = 1.0) -> dict[str, float]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens = [t for t in _TOKEN_RE.findall(normalized) if len(t) >= 2 and t not in _LEX_STOPWORDS]
    counts = Counter(tokens)
    weighted: dict[str, float] = {}
    for tok, cnt in counts.items():
        val = float(cnt) * scale
        weighted[tok] = weighted.get(tok, 0.0) + val
        stem = _light_stem(tok)
        if stem != tok and len(stem) >= 3:
            stem_key = f"__stem__:{stem}"
            weighted[stem_key] = weighted.get(stem_key, 0.0) + 0.6 * val
    return weighted


@dataclass(slots=True)
class _IndexedPaper:
    uid: str
    paper: PaperIn
    norm_text: str
    term_freqs: dict[str, float]
    doc_len: float


def _build_canonical_uid_and_aliases(paper: PaperIn, index: int) -> tuple[str, set[str]]:
    norm_doi = normalize_doi(paper.doi)
    norm_arxiv = strip_arxiv_version(paper.arxiv_id)
    norm_pmid = _PMID_CLEAN_RE.sub("", paper.pmid.strip()).strip("/ ").lower() if paper.pmid else None
    norm_t = normalize_title(paper.title)

    primary = (
        norm_doi
        or (norm_arxiv.lower() if norm_arxiv else None)
        or (f"pmid:{norm_pmid}" if norm_pmid else None)
        or (f"title:{norm_t}" if norm_t else None)
        or f"paper:{index}"
    )

    aliases: set[str] = {primary.lower()}
    if norm_doi:
        aliases.add(norm_doi)
        aliases.add(f"doi:{norm_doi}")
    if norm_arxiv:
        low_ax = norm_arxiv.lower()
        aliases.add(low_ax)
        aliases.add(f"arxiv:{low_ax}")
    if norm_pmid:
        aliases.add(norm_pmid)
        aliases.add(f"pmid:{norm_pmid}")
    if norm_t:
        aliases.add(norm_t)
        aliases.add(f"title:{norm_t}")
    return primary, aliases


def _resolve_relevant_key(raw_key: str, alias_to_uid: Mapping[str, str]) -> str:
    cleaned = raw_key.strip()
    low = cleaned.lower()
    if low in alias_to_uid:
        return alias_to_uid[low]

    if low.startswith(("doi:", "http://doi.org/", "https://doi.org/", "https://dx.doi.org/", "10.")):
        nd = normalize_doi(cleaned)
        if nd and nd in alias_to_uid:
            return alias_to_uid[nd]

    na = strip_arxiv_version(cleaned)
    if na and na.lower() in alias_to_uid:
        return alias_to_uid[na.lower()]

    if low.startswith("pmid:"):
        np_id = _PMID_CLEAN_RE.sub("", cleaned).strip("/ ").lower()
        if np_id in alias_to_uid:
            return alias_to_uid[np_id]

    nt = normalize_title(cleaned.removeprefix("title:").removeprefix("TITLE:"))
    if nt and nt in alias_to_uid:
        return alias_to_uid[nt]

    return f"__missing__:{low}"


def _passes_filters(paper: PaperIn, plan: QueryPlan) -> bool:
    date_from = date(plan.filters.year_from, 1, 1) if plan.filters.year_from is not None else None
    date_to = date(plan.filters.year_to, 12, 31) if plan.filters.year_to is not None else None
    if paper.first_published is not None:
        if date_from is not None and paper.first_published < date_from:
            return False
        if date_to is not None and paper.first_published > date_to:
            return False
    return True


def _score_bm25f_lexical(
    plan: QueryPlan,
    indexed_corpus: Sequence[_IndexedPaper],
    doc_freqs: Mapping[str, int],
    avg_doc_len: float,
    allowed_indices: AbstractSet[int],
) -> dict[int, int]:
    """Compute weighted BM25F (Title weight A=2.5, Abstract weight B=1.0) lexical ranks (1-indexed)."""
    n_docs = len(indexed_corpus)
    if n_docs == 0 or not allowed_indices:
        return {}

    query_text = " ".join([*plan.keywords.must, *plan.keywords.should, plan.semantic_query])
    raw_q_terms = _extract_weighted_terms(query_text, scale=1.0)
    exclude_terms = {
        tok.lower()
        for phrase in plan.keywords.exclude
        for tok in _TOKEN_RE.findall(unicodedata.normalize("NFKC", phrase).lower())
        if len(tok) >= 2
    }

    q_weights: dict[str, float] = {}
    for term, weight in raw_q_terms.items():
        base_tok = term.removeprefix("__stem__:")
        if base_tok in _META_QUERY_TERMS:
            q_weights[term] = 0.20 * weight
        else:
            q_weights[term] = weight

    multi_phrases = [
        " ".join(_TOKEN_RE.findall(unicodedata.normalize("NFKC", p).lower()))
        for p in plan.keywords.must
        if len(_TOKEN_RE.findall(p)) >= 2
    ]

    k1 = 1.2
    b = 0.75
    eff_avg_len = avg_doc_len if avg_doc_len > 0.0 else 1.0

    scored: list[tuple[float, int]] = []
    for idx in sorted(allowed_indices):
        doc = indexed_corpus[idx]
        if exclude_terms and any(ex in doc.term_freqs for ex in exclude_terms):
            continue

        score = 0.0
        norm_factor = k1 * (1.0 - b + b * (doc.doc_len / eff_avg_len))
        for term, q_w in q_weights.items():
            tf = doc.term_freqs.get(term, 0.0)
            if tf <= 0.0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
            tf_norm = (tf * (k1 + 1.0)) / (tf + norm_factor)
            score += idf * tf_norm * math.sqrt(q_w)

        for phrase in multi_phrases:
            if phrase and phrase in doc.norm_text:
                score += 1.5

        if score > 0.0:
            scored.append((score, idx))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return {doc_idx: rank_pos for rank_pos, (_, doc_idx) in enumerate(scored, start=1)}


def evaluate_recall_benchmark(
    queries_path: Path | str | None = None,
    embedder: Embedder | None = None,
    *,
    rrf_k: int = 60,
) -> dict[str, Any]:
    """Run query planning -> dedup/merge -> embedding -> hybrid RRF ranking on the S1 benchmark suite."""
    resolved_queries_path = (
        Path(queries_path) if queries_path is not None else (_locate_default_benchmarks_dir() / "recall_queries.json")
    )
    doc = json.loads(resolved_queries_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in {resolved_queries_path}")

    raw_queries = doc.get("queries", [])
    raw_corpus = doc.get("corpus", [])
    if not isinstance(raw_queries, list) or not isinstance(raw_corpus, list):
        raise ValueError("Benchmark JSON must contain 'queries' and 'corpus' lists")

    raw_papers = [PaperIn.model_validate(item) for item in raw_corpus]
    deduped_papers = dedup_and_merge(raw_papers)

    active_embedder: Embedder = embedder if embedder is not None else DeterministicHashEmbedder(dim=384)

    indexed_corpus: list[_IndexedPaper] = []
    alias_to_uid: dict[str, str] = {}
    used_uids: set[str] = set()
    doc_freqs: Counter[str] = Counter()

    for idx, paper in enumerate(deduped_papers):
        base_uid, aliases = _build_canonical_uid_and_aliases(paper, idx)
        uid = base_uid if base_uid not in used_uids else f"{base_uid}#{idx}"
        used_uids.add(uid)
        for alias in aliases:
            alias_to_uid.setdefault(alias, uid)

        title_terms = _extract_weighted_terms(paper.title, scale=2.5)
        abs_terms = _extract_weighted_terms(paper.abstract or "", scale=1.0)
        merged_terms: dict[str, float] = dict(title_terms)
        for term, val in abs_terms.items():
            merged_terms[term] = merged_terms.get(term, 0.0) + val

        for term in merged_terms:
            doc_freqs[term] += 1

        combined_norm = " ".join(
            _TOKEN_RE.findall(unicodedata.normalize("NFKC", f"{paper.title} {paper.abstract or ''}").lower())
        )
        doc_len = sum(v for k, v in merged_terms.items() if not k.startswith("__stem__:"))
        indexed_corpus.append(
            _IndexedPaper(
                uid=uid,
                paper=paper,
                norm_text=combined_norm,
                term_freqs=merged_terms,
                doc_len=doc_len,
            )
        )

    avg_doc_len = sum(item.doc_len for item in indexed_corpus) / float(len(indexed_corpus)) if indexed_corpus else 1.0

    paper_texts = [format_paper_text(p.title, p.abstract) for p in deduped_papers]
    doc_vectors = active_embedder.embed_texts(paper_texts)
    doc_matrix = (
        np.asarray(doc_vectors, dtype=np.float64)
        if doc_vectors
        else np.zeros((0, active_embedder.dim), dtype=np.float64)
    )

    per_query_results: list[dict[str, Any]] = []
    eff_rrf_k = float(max(1, rrf_k))

    for entry in raw_queries:
        if not isinstance(entry, dict):
            continue
        qid = str(entry.get("id", "")).strip()
        raw_query = str(entry.get("query", "")).strip()
        rel_keys_raw = entry.get("relevant_keys", [])
        raw_filters = entry.get("filters")
        q_filters = QueryFilters.model_validate(raw_filters) if isinstance(raw_filters, dict) else None

        plan = build_fallback_plan(raw_query, filters=q_filters)
        target_uids = {
            _resolve_relevant_key(str(rk), alias_to_uid) for rk in rel_keys_raw if isinstance(rk, str) and rk.strip()
        }

        allowed_indices = {idx for idx, item in enumerate(indexed_corpus) if _passes_filters(item.paper, plan)}

        ranked_uids: list[str] = []
        if allowed_indices and len(indexed_corpus) > 0:
            lex_ranks = _score_bm25f_lexical(
                plan=plan,
                indexed_corpus=indexed_corpus,
                doc_freqs=doc_freqs,
                avg_doc_len=avg_doc_len,
                allowed_indices=allowed_indices,
            )

            q_vec = np.asarray(active_embedder.embed_query(plan.semantic_query), dtype=np.float64)
            cosines = doc_matrix @ q_vec

            sem_sorted = sorted(allowed_indices, key=lambda i: (-float(cosines[i]), i))
            sem_ranks = {doc_idx: rank_pos for rank_pos, doc_idx in enumerate(sem_sorted, start=1)}

            fused: list[tuple[float, float, int]] = []
            for doc_idx in allowed_indices:
                lex_r = lex_ranks.get(doc_idx)
                sem_r = sem_ranks[doc_idx]
                rrf_score = (1.0 / (eff_rrf_k + float(lex_r)) if lex_r is not None else 0.0) + (
                    1.0 / (eff_rrf_k + float(sem_r))
                )
                fused.append((rrf_score, float(cosines[doc_idx]), doc_idx))

            fused.sort(key=lambda item: (-item[0], -item[1], item[2]))
            ranked_uids = [indexed_corpus[doc_idx].uid for _, _, doc_idx in fused]

        r10 = recall_at_k(ranked_uids, target_uids, k=10)
        r20 = recall_at_k(ranked_uids, target_uids, k=20)
        p10 = precision_at_k(ranked_uids, target_uids, k=10)
        rr = reciprocal_rank(ranked_uids, target_uids)
        n10 = ndcg_at_k(ranked_uids, target_uids, k=10)
        n20 = ndcg_at_k(ranked_uids, target_uids, k=20)

        per_query_results.append(
            {
                "id": qid,
                "query": raw_query,
                "language": plan.language,
                "intent": plan.intent,
                "semantic_query": plan.semantic_query,
                "relevant_count": len(target_uids),
                "recall_at_10": r10,
                "recall_at_20": r20,
                "precision_at_10": p10,
                "mrr": rr,
                "reciprocal_rank": rr,
                "ndcg_at_10": n10,
                "ndcg_at_20": n20,
                "top_ranked": ranked_uids[:10],
            }
        )

    q_count = len(per_query_results)
    if q_count > 0:
        macro_metrics = {
            "recall_at_10": sum(item["recall_at_10"] for item in per_query_results) / float(q_count),
            "recall_at_20": sum(item["recall_at_20"] for item in per_query_results) / float(q_count),
            "precision_at_10": sum(item["precision_at_10"] for item in per_query_results) / float(q_count),
            "mrr": sum(item["mrr"] for item in per_query_results) / float(q_count),
            "ndcg_at_10": sum(item["ndcg_at_10"] for item in per_query_results) / float(q_count),
            "ndcg_at_20": sum(item["ndcg_at_20"] for item in per_query_results) / float(q_count),
        }
    else:
        macro_metrics = {
            "recall_at_10": 0.0,
            "recall_at_20": 0.0,
            "precision_at_10": 0.0,
            "mrr": 0.0,
            "ndcg_at_10": 0.0,
            "ndcg_at_20": 0.0,
        }

    logger.info(
        "recall_benchmark_evaluated",
        query_count=q_count,
        raw_corpus_size=len(raw_papers),
        corpus_size=len(deduped_papers),
        recall_at_10=round(macro_metrics["recall_at_10"], 4),
        recall_at_20=round(macro_metrics["recall_at_20"], 4),
        mrr=round(macro_metrics["mrr"], 4),
        ndcg_at_10=round(macro_metrics["ndcg_at_10"], 4),
    )

    return {
        "version": int(doc.get("version", 1)),
        "status": "ok",
        "query_count": q_count,
        "raw_corpus_size": len(raw_papers),
        "corpus_size": len(deduped_papers),
        "metrics": macro_metrics,
        "queries": per_query_results,
    }


def _extract_metrics_map(data: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = data.get("metrics")
    if isinstance(nested, Mapping):
        return nested
    return data


def check_regression(
    current_metrics: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
    tolerance: float = 0.005,
) -> tuple[bool, list[str]]:
    """Compare current macro metrics against baseline gated metrics within ``tolerance``."""
    cur_map = _extract_metrics_map(current_metrics)
    base_map = _extract_metrics_map(baseline_metrics)
    eff_tol = max(0.0, float(tolerance))

    reasons: list[str] = []
    for metric_key in GATED_METRICS:
        if metric_key not in base_map:
            continue
        base_val = float(base_map[metric_key])
        if metric_key not in cur_map:
            reasons.append(f"{metric_key} missing from current evaluation (baseline={base_val:.4f})")
            continue
        cur_val = float(cur_map[metric_key])
        drop = base_val - cur_val
        if drop > eff_tol + 1e-9:
            reasons.append(
                f"{metric_key} dropped by {drop:.4f} (current={cur_val:.4f}, "
                f"baseline={base_val:.4f}, tolerance={eff_tol:.4f})"
            )

    return (len(reasons) == 0), reasons


def get_recall_report(
    baseline_path: Path | str | None = None,
    queries_path: Path | str | None = None,
    *,
    embedder: Embedder | None = None,
    tolerance: float | None = None,
) -> dict[str, Any]:
    """Evaluate the S1 recall benchmark suite and compare results against ``benchmarks/baseline.json``."""
    default_dir = _locate_default_benchmarks_dir()
    resolved_baseline = Path(baseline_path) if baseline_path is not None else (default_dir / "baseline.json")
    resolved_queries = Path(queries_path) if queries_path is not None else (default_dir / "recall_queries.json")

    baseline_doc: dict[str, Any] = {"version": 1, "status": "missing", "tolerance": 0.005, "metrics": {}}
    if resolved_baseline.is_file():
        loaded = json.loads(resolved_baseline.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            baseline_doc = loaded

    eff_tolerance = float(tolerance) if tolerance is not None else float(baseline_doc.get("tolerance", 0.005))
    eval_result = evaluate_recall_benchmark(queries_path=resolved_queries, embedder=embedder)

    baseline_status = str(baseline_doc.get("status", "active"))
    passed, regressions = check_regression(
        eval_result["metrics"],
        baseline_doc.get("metrics", {}),
        tolerance=eff_tolerance,
    )
    if baseline_status in {"placeholder", "missing"}:
        passed = False
        regressions = [f"baseline status is {baseline_status!r}", *regressions]

    return {
        "version": eval_result["version"],
        "status": "passed" if passed else "regression",
        "passed": passed,
        "tolerance": eff_tolerance,
        "regressions": regressions,
        "query_count": eval_result["query_count"],
        "raw_corpus_size": eval_result["raw_corpus_size"],
        "corpus_size": eval_result["corpus_size"],
        "metrics": eval_result["metrics"],
        "baseline": baseline_doc,
        "queries": eval_result["queries"],
    }
