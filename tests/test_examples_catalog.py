"""``examples/`` holds only the README, the notebooks and the reproduction package; the
``run.py`` command line starts, prints its usage and exits without training."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_EXAMPLES = _REPO / "examples"
_RUN = _EXAMPLES / "reproduction" / "run.py"


def test_examples_top_level_is_readme_notebooks_figures_and_reproduction():
    names = {p.name for p in _EXAMPLES.iterdir() if p.name != "__pycache__"}
    assert names == {"README.md", "notebooks", "figures", "reproduction"}


@pytest.mark.parametrize("command", [None, "list", "run", "eval", "lm"])
def test_run_help_exits_zero_from_any_working_directory(tmp_path, command):
    args = [sys.executable, str(_RUN), *([command] if command else []), "--help"]
    proc = subprocess.run(
        args, cwd=tmp_path, capture_output=True, text=True, timeout=300, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout.lower()
