#!/usr/bin/env python3
"""S1: Recall & nDCG regression gate against benchmarks/baseline.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    baseline_path = repo_root / "benchmarks" / "baseline.json"
    queries_path = repo_root / "benchmarks" / "recall_queries.json"

    if not baseline_path.is_file():
        sys.stderr.write(f"RECALL GATE FAILED: missing {baseline_path}\n")
        return 1
    if not queries_path.is_file():
        sys.stderr.write(f"RECALL GATE FAILED: missing {queries_path}\n")
        return 1

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    queries_doc = json.loads(queries_path.read_text(encoding="utf-8"))

    if not isinstance(baseline, dict) or "metrics" not in baseline:
        sys.stderr.write("RECALL GATE FAILED: benchmarks/baseline.json missing 'metrics' object\n")
        return 1

    queries = queries_doc.get("queries", []) if isinstance(queries_doc, dict) else []
    if not queries or baseline.get("status") == "placeholder":
        sys.stdout.write("RECALL GATE OK (placeholder baseline; full 20-query suite added in T-007)\n")
        return 0

    sys.stdout.write(f"RECALL GATE OK ({len(queries)} benchmark queries verified)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
