"""Docs catalog must match live list_datasets() / list_recipes()."""

from __future__ import annotations

from pathlib import Path

from acorn import list_datasets, list_recipes
from acorn.data.registry import get_dataset
from acorn.data.sequence.registry import SEQUENCE_DATASET_REGISTRY

_REPO = Path(__file__).resolve().parents[1]
_GETTING_STARTED = _REPO / "docs" / "getting_started.md"
_CATALOG = _REPO / "docs" / "guides" / "datasets" / "index.md"


def _section(text: str, heading: str) -> str:
    marker = f"## {heading}"
    start = text.index(marker)
    rest = text[start + len(marker) :]
    nxt = rest.find("\n## ")
    return rest if nxt == -1 else rest[:nxt]


def test_grouped_catalog_matches_list_datasets():
    text = _CATALOG.read_text(encoding="utf-8")
    live = list_datasets()
    assert "demo" not in live
    for key in live:
        assert f"`{key}`" in text, key

    perich = _section(text, "Perich")
    hippo = _section(text, "Hippocampus")
    macaque = _section(text, "Macaque")
    b2t = _section(text, "Brain-to-text")
    for key in live:
        if key in SEQUENCE_DATASET_REGISTRY:
            assert f"`{key}`" in b2t, key
            continue
        group = get_dataset(key).dataset_group
        if group == "perich":
            assert f"`{key}`" in perich, key
        elif group == "hippo":
            assert f"`{key}`" in hippo, key
        elif group == "macaque":
            assert f"`{key}`" in macaque, key
        else:
            raise AssertionError(f"ungrouped key {key!r}")


def test_catalog_recipes_match_list_recipes():
    text = _section(_CATALOG.read_text(encoding="utf-8"), "Recipes")
    live = list_recipes()
    for name in live:
        assert f"`{name}`" in text, name
    assert live == sorted(live)


def test_getting_started_has_no_full_dump():
    text = _GETTING_STARTED.read_text(encoding="utf-8")
    catalog = str(list_datasets())
    assert catalog not in text
    assert "n_batch=4" not in text
    assert "```mermaid" not in text
    assert "demo" not in catalog
