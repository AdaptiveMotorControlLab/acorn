"""Fail-fast import surface used by CI collection (no training, no data)."""

from __future__ import annotations


def test_import_acorn_and_cebra_helper():
    import acorn
    import cebra.helper
    import cebra.io

    assert acorn.__version__
    assert hasattr(cebra.helper, "parse_version")


def test_import_vendored_xds():
    from acorn.utils.xds_path import ensure_xds_on_path

    xds_dir = ensure_xds_on_path()
    import xds

    assert xds_dir.is_dir()
    assert hasattr(xds, "lab_data")
