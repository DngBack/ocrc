"""Ensure repo root is on sys.path when running scripts/ as files."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_repo_root() -> Path:
    """Insert repository root (parent of `oscrc/`) into sys.path."""
    # oscrc/utils/script_path.py -> parents[2] = repo root
    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    s = str(repo_root)
    if s not in sys.path:
        sys.path.insert(0, s)
    return repo_root
