"""Locate the vendored XDS Python package on ``sys.path`` (cwd-independent)."""

from __future__ import annotations

import sys
from pathlib import Path

from acorn.utils.vendor_path import ensure_repo_root_on_path

_REPO_ROOT = ensure_repo_root_on_path()
_XDS_PYTHON_DIR = _REPO_ROOT / "xds" / "xds_python"


def ensure_xds_on_path() -> Path:
    """Prepend the vendored ``xds/xds_python`` directory to ``sys.path`` if needed.

    Returns the absolute path that was ensured.
    """
    path = str(_XDS_PYTHON_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    return _XDS_PYTHON_DIR
