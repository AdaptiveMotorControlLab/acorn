"""``import acorn`` works from any directory, with the vendored trees, and leaves ``sys.path`` alone.

Run in a fresh interpreter started in an empty directory, so nothing is found through the
repository checkout or the current working directory. The same interpreter checks that importing
the package has no side effects: it neither starts Docker (``acorn.lm``) nor loads matplotlib
(``acorn.viz`` is an optional extra).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[1] / "acorn"

_PROGRAM = """
import subprocess
import sys

before = list(sys.path)
real_run = subprocess.run


def guarded_run(args, *a, **k):
    first = args[0] if isinstance(args, (list, tuple)) and args else str(args).split()[0]
    assert "docker" not in str(first), f"importing acorn invoked docker: {args}"
    return real_run(args, *a, **k)


subprocess.run = guarded_run

import acorn
import acorn.lm
import acorn.viz
from acorn.lm import rescore_export

assert callable(rescore_export)
assert "matplotlib" not in sys.modules, "importing acorn.viz loaded matplotlib"
subprocess.run = real_run

import acorn._vendor.cebra
import acorn._vendor.xds
import py7zr  # dataset archives
from acorn._vendor.cebra.helper import parse_version
from acorn._vendor.xds import lab_data

assert sys.path == before, f"importing acorn edited sys.path: {before} -> {sys.path}"
assert acorn.__version__
assert callable(lab_data) and callable(parse_version)
print(acorn.__file__)
print(acorn._vendor.xds.__file__)
"""


def test_package_and_vendored_trees_import_from_an_empty_directory(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", _PROGRAM],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    acorn_file, xds_file = (Path(line) for line in proc.stdout.split())
    assert acorn_file.parent == _PACKAGE  # the checkout under test, not another install
    assert xds_file.parent == _PACKAGE / "_vendor" / "xds"
