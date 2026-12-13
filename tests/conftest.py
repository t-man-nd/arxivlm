"""Shared pytest fixtures for arxivLM unit, integration, and e2e tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

_API_KEY_ENV_VARS = (
    "GEMINI_API_KEY",
    "OPENALEX_API_KEY",
    "S2_API_KEY",
    "NCBI_API_KEY",
)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository (or active git worktree) root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def fixtures_dir(repo_root: Path) -> Path:
    """Return path to recorded A4 API fixtures directory."""
    return repo_root / "tests" / "fixtures"


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Strip ARXIVLM_* and external API key variables from os.environ for isolated config tests."""
    for key in list(os.environ):
        if key.startswith("ARXIVLM_") or key in _API_KEY_ENV_VARS:
            monkeypatch.delenv(key, raising=False)
    return monkeypatch
