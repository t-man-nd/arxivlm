#!/usr/bin/env python3
"""S1: Recall & nDCG regression gate against benchmarks/baseline.json."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path


def _build_parser(default_baseline: Path, default_queries: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the S1 20-query recall & nDCG benchmark regression gate.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=default_baseline,
        help="Path to baseline metrics JSON (default: benchmarks/baseline.json)",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=default_queries,
        help="Path to benchmark queries & corpus JSON (default: benchmarks/recall_queries.json)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Maximum permitted drop on gated metrics before failing (default: baseline tolerance or 0.005)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from arxivlm.eval.benchmark import get_recall_report

    parser = _build_parser(
        default_baseline=repo_root / "benchmarks" / "baseline.json",
        default_queries=repo_root / "benchmarks" / "recall_queries.json",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    baseline_path: Path = args.baseline
    queries_path: Path = args.queries

    if not baseline_path.is_file():
        sys.stderr.write(f"RECALL GATE FAILED: missing baseline file {baseline_path}\n")
        return 1
    if not queries_path.is_file():
        sys.stderr.write(f"RECALL GATE FAILED: missing benchmark queries file {queries_path}\n")
        return 1

    try:
        report = get_recall_report(
            baseline_path=baseline_path,
            queries_path=queries_path,
            tolerance=args.tolerance,
        )
    except Exception as exc:
        sys.stderr.write(f"RECALL GATE FAILED: evaluation error: {exc}\n")
        return 1

    metrics = report["metrics"]
    q_count = report["query_count"]
    corpus_size = report["corpus_size"]
    tol = report["tolerance"]

    if q_count == 0:
        sys.stderr.write("RECALL GATE FAILED: benchmark suite contains 0 queries\n")
        return 1

    summary = (
        f"Recall@10={metrics['recall_at_10']:.4f} "
        f"Recall@20={metrics['recall_at_20']:.4f} "
        f"Precision@10={metrics['precision_at_10']:.4f} "
        f"MRR={metrics['mrr']:.4f} "
        f"nDCG@10={metrics['ndcg_at_10']:.4f} "
        f"(queries={q_count}, corpus={corpus_size}, tolerance={tol:.4f})"
    )

    if not report["passed"]:
        sys.stderr.write(f"RECALL GATE FAILED: {summary}\n")
        for reason in report["regressions"]:
            sys.stderr.write(f"  - {reason}\n")
        return 1

    sys.stdout.write(f"RECALL GATE PASSED: {summary}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
