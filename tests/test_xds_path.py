"""Regression: vendored xds import must work independent of cwd."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


def test_ensure_xds_on_path_from_non_repo_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert Path.cwd() == tmp_path

    from acorn.utils.xds_path import ensure_xds_on_path

    xds_dir = ensure_xds_on_path()
    if not xds_dir.is_dir():
        pytest.skip("local xds fork is not part of the git snapshot")
    assert (xds_dir / "xds.py").is_file()
    assert str(xds_dir) in sys.path

    import xds

    assert hasattr(xds, "lab_data")
    assert Path(xds.__file__).resolve().parent == xds_dir.resolve()
