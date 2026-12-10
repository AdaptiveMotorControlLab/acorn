"""The paper-figure notebooks are executed, clean and listed (structure only; nothing is run here).

Every notebook in ``examples/figures/`` is stored with its figures and nothing else, hides its code in
the docs, downloads its data from the figures dataset on Hugging Face and has a card on the Figures page.
"""

from __future__ import annotations

import re
from pathlib import Path

import nbformat
import pytest

from tests import vocabulary_rules as rules

_REPO = Path(__file__).resolve().parents[1]
_FIGURE_DIR = _REPO / "examples" / "figures"
_INDEX = (_REPO / "docs" / "figures" / "index.md").read_text(encoding="utf-8")
_IMAGE_MIMES = ("image/png", "image/svg+xml")
_DATA_REPO = "MLAdaptiveIntelligence/acorn-figures"

NOTEBOOKS = sorted(path.stem for path in _FIGURE_DIR.glob("*.ipynb"))


def test_figure_notebooks_exist():
    assert NOTEBOOKS == [
        "figure_1",
        "figure_2",
        "figure_3",
        "figure_4",
        "figure_5",
        "figure_s2_s4",
        "figure_s5",
    ]


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_figure_notebook_is_clean(name):
    nb = nbformat.read(_FIGURE_DIR / f"{name}.ipynb", as_version=4)
    cells = nb.cells
    assert cells[0].cell_type == "markdown" and cells[0].source.startswith("# Figure")

    n_images = 0
    for cell in cells:
        if cell.cell_type != "code":
            continue
        assert "hide-input" in cell.metadata.get("tags", []), "code cells are folded in the docs"
        for out in cell.outputs:
            assert out.output_type == "display_data", f"{name}: unexpected {out.output_type} output"
            n_images += any(mime in out.data for mime in _IMAGE_MIMES)
    assert n_images >= 1

    code = "\n".join(cell.source for cell in cells if cell.cell_type == "code")
    for repo in re.findall(r'hf_hub_download\(\s*"([^"]+)"', code):
        assert repo == _DATA_REPO
    writes = r"\.mkdir\(|\.write_(?:text|bytes)\(|open\([^)]*[\"']w"
    assert not re.search(writes, code), "the notebooks write no files"

    prose = "\n".join(cell.source for cell in cells if cell.cell_type == "markdown")
    assert rules.find(prose + "\n" + code) == []
    assert rules.find(prose, rules.BANNED_IN_PROSE) == []


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_figure_notebook_has_a_card(name):
    assert f":link: notebooks/{name}\n" in _INDEX
    assert f"<notebooks/{name}>" in _INDEX
    assert (_REPO / "docs" / "_static" / "thumbs" / f"{name}.png").is_file()
