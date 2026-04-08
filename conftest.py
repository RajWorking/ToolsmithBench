"""Repo-root pytest configuration.

Running `pytest -q` from the repository root should be enough to collect
both the harness tests and the shipped family-local tests.
"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT / "toolsmithbench"

for path in (ROOT, PACKAGE_ROOT):
    resolved = str(path)
    if resolved not in sys.path:
        sys.path.insert(0, resolved)
