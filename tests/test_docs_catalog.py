"""Docs catalog must match live list_datasets()."""

from __future__ import annotations

import re
from pathlib import Path

from acorn import list_datasets

_GETTING_STARTED = Path(__file__).resolve().parents[1] / "docs" / "getting_started.md"


def test_getting_started_catalog_matches_list_datasets():
    text = _GETTING_STARTED.read_text(encoding="utf-8")
    catalog = str(list_datasets())
    fences = re.findall(r"```python\n(.*?)```", text, re.S)
    assert any(catalog in block for block in fences)
    assert "demo" not in catalog
    assert "n_batch=4" not in text
    assert "```mermaid" not in text
