"""Vendored XDS Python loader.

``xds_python/`` is a package (relative imports) so ``lab_data`` is importable
as ``from acorn._vendor.xds import lab_data`` without touching ``sys.path``.
"""

from __future__ import annotations

from .xds_python import lab_data

__all__ = ["lab_data"]
