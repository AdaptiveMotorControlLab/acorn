"""The language-model stage ships its Docker sidecars inside the installed package."""

from __future__ import annotations

import tomllib
from importlib.resources import files
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_LM_DIR = _REPO / "acorn" / "lm"
_SIDECARS = {
    "kaldi": ("Dockerfile", "decode_worker.py"),
    "neural": ("Dockerfile", "worker.py"),
}


def test_sidecar_files_are_importable_resources():
    for sidecar, names in _SIDECARS.items():
        for name in names:
            resource = files("acorn.lm") / "sidecar" / sidecar / name
            assert resource.is_file(), f"missing packaged file sidecar/{sidecar}/{name}"


def test_every_sidecar_file_is_declared_as_package_data():
    pyproject = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = pyproject["tool"]["setuptools"]["package-data"]["acorn.lm"]
    shipped = {path for pattern in patterns for path in _LM_DIR.glob(pattern)}
    sidecar_files = {
        path
        for path in (_LM_DIR / "sidecar").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    unshipped = sorted(p.relative_to(_LM_DIR).as_posix() for p in sidecar_files - shipped)
    assert not unshipped, f"sidecar files that would be missing from the wheel: {unshipped}"
