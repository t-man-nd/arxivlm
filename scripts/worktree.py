#!/usr/bin/env python3
"""A3: Git worktree lifecycle helper for isolated parallel agent work."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WT_DIR = ROOT / ".worktrees"


def run(cmd: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=True)


def create_wt(branch: str, base: str = "HEAD") -> int:
    WT_DIR.mkdir(parents=True, exist_ok=True)
    target = WT_DIR / branch
    if target.exists():
        print(str(target))
        return 0
    branches = run(["git", "branch", "--list", branch]).stdout.strip()
    if branches:
        run(["git", "worktree", "add", str(target), branch])
    else:
        run(["git", "worktree", "add", "-b", branch, str(target), base])
    # Share root .venv via symlink if present so uv runs instantly without duplicating space
    root_venv = ROOT / ".venv"
    wt_venv = target / ".venv"
    if root_venv.exists() and not wt_venv.exists():
        wt_venv.symlink_to(root_venv)
    print(str(target))
    return 0


def remove_wt(branch: str) -> int:
    target = WT_DIR / branch
    wt_venv = target / ".venv"
    if wt_venv.is_symlink():
        wt_venv.unlink()
    if target.exists():
        subprocess.run(["git", "worktree", "remove", "--force", str(target)], cwd=ROOT, check=False)
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
    subprocess.run(["git", "worktree", "prune"], cwd=ROOT, check=False)
    return 0


def merge_wt(branch: str, message: str | None = None) -> int:
    target = WT_DIR / branch
    if target.exists():
        wt_venv = target / ".venv"
        if wt_venv.is_symlink():
            wt_venv.unlink()
        status = run(["git", "status", "--porcelain"], cwd=target).stdout.strip()
        if status:
            run(["git", "add", "-A"], cwd=target)
            commit_msg = message or f"feat({branch}): complete ticket {branch}"
            run(["git", "commit", "-m", commit_msg], cwd=target)
    run(["git", "merge", "--no-ff", branch, "-m", message or f"Merge {branch}"], cwd=ROOT)
    remove_wt(branch)
    print(f"Merged and cleaned worktree {branch}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="A3 worktree manager")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("branch")
    c.add_argument("--base", default="HEAD")
    m = sub.add_parser("merge")
    m.add_argument("branch")
    m.add_argument("-m", "--message", default=None)
    r = sub.add_parser("remove")
    r.add_argument("branch")

    args = p.parse_args()
    try:
        if args.cmd == "create":
            return create_wt(args.branch, args.base)
        if args.cmd == "merge":
            return merge_wt(args.branch, args.message)
        if args.cmd == "remove":
            return remove_wt(args.branch)
    except subprocess.CalledProcessError as exc:
        sys.stderr.write(f"worktree error ({exc.cmd}):\n{exc.stderr}\n{exc.stdout}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
