"""Ensure the repo root (home of vendored ``cebra/``) is on ``sys.path``.

``cebra`` is a drifted local fork living next to the ``acorn`` package, not
a PyPI dependency. Console scripts and imports from outside the repo root need
this bootstrap so ``import cebra`` resolves to that fork.
"""

from __future__ import annotations

import sys
from pathlib import Path

# acorn/utils/vendor_path.py → repo root is parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[2]


def ensure_repo_root_on_path() -> Path:
    """Prepend the repository root to ``sys.path`` if needed."""
    path = str(_REPO_ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)
    return _REPO_ROOT
