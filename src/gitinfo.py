"""Current git commit for ledger traceability (audit Major 3).

Returns the short hash of HEAD in this repo, or ``"local-staging"`` when
git is unavailable or this tree is not a repo — the honest pre-git
placeholder the ledger used before 2026-12-09.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


def current_commit(root: Path | None = None) -> str:
    root = root or Path(__file__).resolve().parent.parent
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root, capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "local-staging"
