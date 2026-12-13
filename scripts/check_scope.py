#!/usr/bin/env python3
"""A1: Enforce role file-ownership, ticket ## Scope, fixture size <= 20KB, and forbidden deps."""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

ROLE_ALLOW: dict[str, list[str]] = {
    "supervisor": [
        "docs/**",
        ".claude/**",
        "scripts/check_scope.py",
        "scripts/worktree.py",
        "scripts/pre_commit_hook.sh",
        "CLAUDE.md",
        "AGENTS.md",
        ".gitignore",
    ],
    "coder": [
        "src/arxivlm/**",
        "migrations/**",
        "alembic.ini",
        "pyproject.toml",
        "uv.lock",
        "scripts/check_recall.py",
        "benchmarks/**",
    ],
    "network-admin": [
        "infra/**",
        "src/arxivlm/sources/http.py",
        "src/arxivlm/core/config.py",
        "scripts/record_fixtures.py",
        "tests/fixtures/**",
    ],
    "tester": [
        "tests/unit/**",
        "tests/integration/**",
        "tests/e2e/**",
        "tests/conftest.py",
    ],
}

ROLE_DENY: dict[str, list[str]] = {
    "coder": ["src/arxivlm/sources/http.py", "tests/**", "infra/**"],
    "network-admin": ["tests/unit/**", "tests/integration/**", "tests/e2e/**"],
    "tester": ["src/**", "infra/**", "migrations/**"],
    "supervisor": [],
}

GLOBAL_FORBIDDEN_FILES = [".env", ".env.*", "data/**", ".worktrees/**", "*.parquet"]
FORBIDDEN_PACKAGES = {"torch", "transformers", "scikit-learn", "sklearn", "redis"}
MAX_FIXTURE_BYTES = 20 * 1024


def matches_any(path: str, patterns: list[str]) -> bool:
    for pat in patterns:
        pat_norm = pat.strip().lstrip("./")
        if fnmatch.fnmatch(path, pat_norm):
            return True
        if pat_norm.endswith("/**"):
            prefix = pat_norm[:-3]
            if path == prefix or path.startswith(prefix + "/"):
                return True
    return False


def parse_ticket_scope(ticket_path: Path) -> dict[str, list[str]]:
    text = ticket_path.read_text(encoding="utf-8")
    in_scope = False
    scopes: dict[str, list[str]] = {"edit": [], "test": [], "read": []}
    for line in text.splitlines():
        if re.match(r"^##\s+Scope\b", line):
            in_scope = True
            continue
        if in_scope and re.match(r"^##\s+", line):
            break
        if in_scope:
            m = re.match(r"^\s*-\s*(edit|test|read)\s*:\s*(.+)$", line)
            if m:
                key = m.group(1)
                items = [x.strip().strip("`") for x in m.group(2).split(",") if x.strip()]
                scopes[key].extend(items)
    return scopes


def changed_files(repo: Path, base: str | None) -> list[str]:
    files: set[str] = set()
    cmds = [["git", "status", "--porcelain", "-uall"]]
    if base:
        cmds.append(["git", "diff", "--name-only", f"{base}...HEAD"])
    for cmd in cmds:
        proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if not line.strip():
                    continue
                if cmd[1] == "status":
                    entry = line[3:].strip()
                    if " -> " in entry:
                        entry = entry.split(" -> ", 1)[1]
                    files.add(entry)
                else:
                    files.add(line.strip())
    return sorted(f for f in files if f)


def check_pyproject(repo: Path) -> list[str]:
    errors: list[str] = []
    pp = repo / "pyproject.toml"
    if not pp.exists():
        return errors
    content = pp.read_text(encoding="utf-8").lower()
    for pkg in FORBIDDEN_PACKAGES:
        if re.search(rf'["\']{re.escape(pkg)}([<>=!~"\'\[\s])', content):
            errors.append(f"Forbidden heavy dependency '{pkg}' found in pyproject.toml")
    return errors


def check_fixtures(repo: Path, files: list[str]) -> list[str]:
    errors: list[str] = []
    for f in files:
        if f.startswith("tests/fixtures/") and not f.endswith("MANIFEST.json"):
            p = repo / f
            if p.is_file() and p.stat().st_size > MAX_FIXTURE_BYTES:
                errors.append(f"Fixture {f} is {p.stat().st_size}B (> {MAX_FIXTURE_BYTES}B limit)")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="A1 scope & ownership checker")
    parser.add_argument("--ticket", type=str, default=None, help="Ticket markdown path")
    parser.add_argument("--role", choices=list(ROLE_ALLOW.keys()), default="supervisor")
    parser.add_argument("--base", type=str, default=None, help="Git base ref to diff against")
    parser.add_argument("--repo", type=str, default=".", help="Repo or worktree root")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    files = changed_files(repo, args.base)
    errors: list[str] = []

    for f in files:
        if f != "infra/.env.example" and f != ".env.example" and matches_any(f, GLOBAL_FORBIDDEN_FILES):
            errors.append(f"Globally forbidden path modified: {f}")

    if args.role != "supervisor":
        allow = ROLE_ALLOW[args.role]
        deny = ROLE_DENY[args.role]
        for f in files:
            if matches_any(f, deny) or not matches_any(f, allow):
                errors.append(f"Role '{args.role}' is NOT allowed to modify '{f}'")

    if args.ticket:
        tpath = Path(args.ticket)
        if not tpath.is_absolute():
            tpath = repo / tpath
        if not tpath.exists():
            errors.append(f"Ticket file not found: {tpath}")
        else:
            scopes = parse_ticket_scope(tpath)
            allowed_ticket: list[str] = []
            if args.role == "tester":
                allowed_ticket = scopes["test"] or ["tests/**"]
            elif args.role in ("coder", "network-admin"):
                allowed_ticket = scopes["edit"] + ["uv.lock"]
            else:
                allowed_ticket = scopes["edit"] + scopes["test"] + ROLE_ALLOW["supervisor"]
            for f in files:
                if args.role != "supervisor" and allowed_ticket and not matches_any(f, allowed_ticket):
                    errors.append(f"File '{f}' is outside ticket {tpath.name} Scope for role '{args.role}'")

    errors.extend(check_pyproject(repo))
    errors.extend(check_fixtures(repo, files))

    if errors:
        sys.stderr.write("SCOPE CHECK FAILED:\n" + "\n".join(f"  - {e}" for e in errors) + "\n")
        return 1
    print(f"SCOPE CHECK OK ({len(files)} changed files checked for role={args.role})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
