#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(git rev-parse --show-toplevel)"
python3 "$REPO_ROOT/scripts/check_scope.py" --role "${ARXIVLM_ROLE:-supervisor}" --repo "$REPO_ROOT"
