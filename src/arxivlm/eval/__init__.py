"""S1 Recall & Ranking Evaluation package."""

from __future__ import annotations

from arxivlm.eval.benchmark import (
    GATED_METRICS,
    check_regression,
    evaluate_recall_benchmark,
    get_recall_report,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = [
    "GATED_METRICS",
    "check_regression",
    "evaluate_recall_benchmark",
    "get_recall_report",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
