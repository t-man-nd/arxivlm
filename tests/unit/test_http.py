"""Spec tests for T-002: infra files, ScholarlyHttpClient, and A4 recorded fixtures."""

from __future__ import annotations

import json
from pathlib import Path
import re

import httpx
import pytest
import respx

from arxivlm.core.config import Settings
from arxivlm.core.errors import RateLimitError, SourceError
from arxivlm.sources.http import ScholarlyHttpClient

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_FIXTURE_BYTES = 20 * 1024
EXPECTED_SOURCES = ("arxiv", "openalex", "crossref", "pubmed", "semantic_scholar")


@pytest.fixture
def test_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Construct Settings with safe test environment defaults."""
    monkeypatch.setenv("ARXIVLM_CONTACT_EMAIL", "tester@example.com")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    return Settings()


def test_docker_compose_contract() -> None:
    """Verify docker-compose uses pgvector:pg16, healthcheck, services, and 127.0.0.1 binding."""
    compose_path = REPO_ROOT / "infra" / "docker-compose.yml"
    assert compose_path.is_file(), f"Missing {compose_path}"
    content = compose_path.read_text(encoding="utf-8")

    assert "pgvector/pgvector:pg16" in content
    assert "pg_isready" in content
    assert "127.0.0.1:8000:8000" in content
    assert "0.0.0.0:8000:8000" not in content
    assert "0.0.0.0:" not in content

    # Ensure no bare "8000:8000" port mapping without 127.0.0.1 host bind
    for line in content.splitlines():
        stripped = line.strip().lstrip("-").strip().strip("\"'")
        assert stripped != "8000:8000", "API port must bind 127.0.0.1:8000:8000, never bare 8000:8000"

    assert "pgdata" in content
    assert "model_cache" in content

    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        for svc in ("db", "api", "worker"):
            assert re.search(rf"^\s{{2}}{svc}\s*:", content, re.MULTILINE), f"Missing service {svc}"
    else:
        parsed = yaml.safe_load(content)
        assert isinstance(parsed, dict)
        services = parsed.get("services", {})
        assert {"db", "api", "worker"} <= set(services.keys())
        api_ports = [str(p) for p in services["api"].get("ports", [])]
        assert api_ports == ["127.0.0.1:8000:8000"]


def test_dockerfile_contract() -> None:
    """Verify Dockerfile uses python:3.12-slim, uv sync --frozen --no-dev, and non-root USER."""
    dockerfile_path = REPO_ROOT / "infra" / "Dockerfile"
    assert dockerfile_path.is_file(), f"Missing {dockerfile_path}"
    content = dockerfile_path.read_text(encoding="utf-8")

    assert "python:3.12-slim" in content
    assert "uv sync --frozen --no-dev" in content

    user_matches = re.findall(r"^\s*USER\s+([^\s#]+)", content, flags=re.MULTILINE | re.IGNORECASE)
    assert user_matches, "Dockerfile must specify a non-root USER"
    final_user = user_matches[-1]
    assert final_user.lower() not in {"root", "0", "0:0"}, (
        f"Dockerfile final USER must be non-root, got {final_user!r}"
    )


def test_env_example_contract() -> None:
    """Verify infra/.env.example documents required configuration and budget variables."""
    env_path = REPO_ROOT / "infra" / ".env.example"
    assert env_path.is_file(), f"Missing {env_path}"
    content = env_path.read_text(encoding="utf-8")

    required_vars = (
        "GEMINI_API_KEY",
        "ARXIVLM_CONTACT_EMAIL",
        "ARXIVLM_LLM_PLANNER_MODEL",
        "ARXIVLM_LLM_ANSWER_MODEL",
        "ARXIVLM_MAX_PAPERS",
        "ARXIVLM_LLM_MAX_TOKENS_PER_QUERY",
        "ARXIVLM_LLM_MAX_COST_USD_PER_QUERY",
        "ARXIVLM_LLM_DAILY_BUDGET_USD",
    )
    defined_keys = {
        m.group(1)
        for line in content.splitlines()
        if (m := re.match(r"^\s*(?:#\s*)?([A-Z0-9_]+)\s*=", line))
    }
    missing = set(required_vars) - defined_keys
    assert not missing, f"Missing documented env vars in .env.example: {sorted(missing)}"


@pytest.mark.asyncio
async def test_http_client_get_and_user_agent(test_settings: Settings) -> None:
    """ScholarlyHttpClient.get returns httpx.Response and sends arxivLM + mailto User-Agent."""
    url = "https://api.openalex.org/works"
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get(url).mock(
            return_value=httpx.Response(200, json={"results": [{"id": "W1"}]})
        )
        async with ScholarlyHttpClient(test_settings) as client:
            response = await client.get(
                source="openalex",
                url=url,
                params={"search": "transformer", "per-page": 2},
                headers={"X-Custom": "check"},
            )

    assert isinstance(response, httpx.Response)
    assert response.status_code == 200
    assert response.json()["results"][0]["id"] == "W1"
    assert route.call_count == 1

    sent_request = route.calls[0].request
    user_agent = sent_request.headers.get("user-agent", "")
    assert "arxivLM" in user_agent
    assert "mailto:" in user_agent
    assert sent_request.headers.get("x-custom") == "check"
    assert sent_request.url.params["search"] == "transformer"


@pytest.mark.asyncio
async def test_http_client_retries_on_429_with_retry_after(test_settings: Settings) -> None:
    """ScholarlyHttpClient honors Retry-After on HTTP 429 and succeeds on subsequent 200."""
    url = "https://api.openalex.org/works"
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get(url).mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0"}),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        async with ScholarlyHttpClient(
            test_settings, max_retries=2, base_backoff=0.01
        ) as client:
            response = await client.get(source="openalex", url=url)

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_http_client_retries_on_503_then_succeeds(test_settings: Settings) -> None:
    """ScholarlyHttpClient retries transient HTTP 503 responses and succeeds on 200."""
    url = "https://api.crossref.org/works"
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get(url).mock(
            side_effect=[
                httpx.Response(503, text="Service Unavailable"),
                httpx.Response(200, json={"status": "ok"}),
            ]
        )
        async with ScholarlyHttpClient(
            test_settings, max_retries=2, base_backoff=0.01
        ) as client:
            response = await client.get(source="crossref", url=url)

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_http_client_retries_on_timeout_then_succeeds(test_settings: Settings) -> None:
    """ScholarlyHttpClient retries transient httpx timeout exceptions."""
    url = "https://api.crossref.org/works"
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get(url).mock(
            side_effect=[
                httpx.ReadTimeout("read timed out"),
                httpx.Response(200, json={"status": "recovered"}),
            ]
        )
        async with ScholarlyHttpClient(
            test_settings, max_retries=2, base_backoff=0.01
        ) as client:
            response = await client.get(source="crossref", url=url)

    assert response.status_code == 200
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_http_client_raises_on_persistent_429(test_settings: Settings) -> None:
    """Persistent HTTP 429 raises RateLimitError or SourceError after exhausting retries."""
    url = "https://api.openalex.org/works"
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get(url).mock(
            return_value=httpx.Response(429, headers={"Retry-After": "0"})
        )
        async with ScholarlyHttpClient(
            test_settings, max_retries=1, circuit_threshold=5, base_backoff=0.01
        ) as client:
            with pytest.raises((RateLimitError, SourceError)):
                await client.get(source="openalex", url=url)

    assert route.call_count >= 2


@pytest.mark.asyncio
async def test_http_client_per_source_circuit_breaker(test_settings: Settings) -> None:
    """Consecutive failures trip the circuit breaker for that source without blocking others."""
    s2_url = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
    oa_url = "https://api.openalex.org/works"

    with respx.mock(assert_all_called=True) as mock_router:
        s2_route = mock_router.get(s2_url).mock(
            return_value=httpx.Response(503, text="Backend unhealthy")
        )
        oa_route = mock_router.get(oa_url).mock(
            return_value=httpx.Response(200, json={"healthy": True})
        )

        async with ScholarlyHttpClient(
            test_settings, max_retries=0, circuit_threshold=2, base_backoff=0.01
        ) as client:
            with pytest.raises(SourceError):
                await client.get(source="semantic_scholar", url=s2_url)
            with pytest.raises(SourceError):
                await client.get(source="semantic_scholar", url=s2_url)

            assert s2_route.call_count == 2

            # Circuit is now open for semantic_scholar: must fail fast without network call
            with pytest.raises(SourceError):
                await client.get(source="semantic_scholar", url=s2_url)
            assert s2_route.call_count == 2

            # Other sources remain healthy
            oa_resp = await client.get(source="openalex", url=oa_url)
            assert oa_resp.status_code == 200
            assert oa_route.call_count == 1


def test_a4_fixtures_manifest_and_file_sizes() -> None:
    """Verify tests/fixtures/MANIFEST.json lists all 5 sources and every fixture is <= 20 KB."""
    fixtures_dir = REPO_ROOT / "tests" / "fixtures"
    manifest_path = fixtures_dir / "MANIFEST.json"
    assert manifest_path.is_file(), f"Missing A4 fixture manifest: {manifest_path}"

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_data, "MANIFEST.json must not be empty"

    serialized = json.dumps(manifest_data).lower()
    for source in EXPECTED_SOURCES:
        assert source in serialized, f"Source {source!r} missing from MANIFEST.json"

    all_files = [p for p in fixtures_dir.rglob("*") if p.is_file()]
    fixture_payloads = [p for p in all_files if p.name != "MANIFEST.json"]
    assert len(fixture_payloads) >= len(EXPECTED_SOURCES), (
        f"Expected recorded fixture files for all {len(EXPECTED_SOURCES)} sources"
    )

    for source in EXPECTED_SOURCES:
        has_source_file = any(
            source in p.relative_to(fixtures_dir).as_posix().lower() for p in fixture_payloads
        )
        assert has_source_file, f"No recorded fixture file found under tests/fixtures/ for {source}"

    for file_path in all_files:
        size = file_path.stat().st_size
        assert 0 < size <= MAX_FIXTURE_BYTES, (
            f"Fixture {file_path.relative_to(REPO_ROOT)} size {size}B exceeds {MAX_FIXTURE_BYTES}B"
        )
