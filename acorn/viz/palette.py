"""ACORN plot palette and paper style: the single source of truth for figure colours.

Saturated colours (``ACORN``, ``ACORN_MULTI``) are for lines and accents. ``PAPER_FILLS``
holds the bar fills used in the paper figures. :func:`color_for` returns the colour
used in the demos, where ACORN is the saturated pink and every rival stays muted.

Seen days and unseen days share one colour; unseen days are drawn with diagonal
hatching (:data:`UNSEEN_HATCH`). Hatching is never used for anything else.

This module does not import matplotlib at import time; only :func:`use_style` and
:func:`style_context` need it.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from acorn.viz import _mpl

__all__ = [
    "ACORN",
    "ACORN_DARK",
    "ACORN_MULTI",
    "CEBRA",
    "GREYS",
    "GROUND_TRUTH",
    "HATCH_DARK",
    "HATCH_LIGHT",
    "INK",
    "METHOD_COLORS",
    "MUTED",
    "PAPER_FILLS",
    "UNSEEN_HATCH",
    "color_for",
    "display_name",
    "hatch_color_for",
    "style_context",
    "use_style",
]

ACORN = "#FF55BB"  # saturated ACORN line colour
ACORN_DARK = "#D6308F"  # ACORN for text and links on light backgrounds
ACORN_MULTI = "#FF8FCB"
CEBRA = "#5FA85F"  # desaturated green used for CEBRA in the demos
INK = "#1F2328"  # text and axes on the white figure background
GROUND_TRUTH = INK  # actual behaviour / ground truth trace: neutral, never a method colour
MUTED = "#6E7781"  # secondary text, divider lines
UNSEEN_HATCH = "////"
HATCH_DARK = "#1A1A1A"
HATCH_LIGHT = "#FFFFFF"

# Bar fills of the paper figures (sampled from the PDF).
PAPER_FILLS: dict[str, str] = {
    "ACORN": "#E78CE3",
    "ACORN-Multi": "#FFA5D2",
    "CEBRA": "#63EB63",
    "POYOP": "#5CB9E8",
    "POYOP-Multi": "#72D4F4",
    "CORP": "#FFBC6B",
    "META": "#A8AEDF",
    "Brain2Qwerty": "#A8AEDF",
    "GRU": "#E2D0D0",
    "GRU-ADV": "#8E827C",
    "CycleGAN": "#B67F48",
    "ADAN": "#D9D933",
    "FDA": "#8FA48F",
    "S5": "#AAAA3D",
    "LFADS": "#8F7DAC",
    "GPFA": "#B45757",
}

# Colours used by the demos: ACORN saturated, CEBRA desaturated green, rivals muted.
METHOD_COLORS: dict[str, str] = {
    **PAPER_FILLS,
    "ACORN": ACORN,
    "ACORN-Multi": ACORN_MULTI,
    "CEBRA": CEBRA,
    "ACORN-RN": "#C58BD6",
    "GRU": "#C9B3B3",
}

GREYS = ("#8B929B", "#A9AFB7", "#6B727B", "#C3C8CE")

_ALIASES = {
    "acorn": "ACORN",
    "singledatasetacorn": "ACORN",
    "acornsingle": "ACORN",
    "acornmulti": "ACORN-Multi",
    "multiacorn": "ACORN-Multi",
    "acornm": "ACORN-Multi",
    "acornrn": "ACORN-RN",
    "cebra": "CEBRA",
    "gru": "GRU",
    "gruadv": "GRU-ADV",
    "poyop": "POYOP",
    "poyopmulti": "POYOP-Multi",
    "corp": "CORP",
    "meta": "META",
    "brain2qwerty": "Brain2Qwerty",
    "cyclegan": "CycleGAN",
    "adan": "ADAN",
    "fda": "FDA",
    "s5": "S5",
    "lfads": "LFADS",
    "gpfa": "GPFA",
}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def display_name(name: str) -> str:
    """Paper spelling of a method name (``"acorn multi"`` -> ``"ACORN-Multi"``).

    Unknown names are returned unchanged.
    """
    return _ALIASES.get(_slug(name), str(name))


def color_for(name: str, *, paper: bool = False) -> str:
    """Colour of a method, matched case-insensitively on its paper name.

    Parameters
    ----------
    name : str
        ``"ACORN"``, ``"ACORN-Multi"``, ``"CEBRA"``, ``"GRU"``, ... Spaces, case and
        hyphens do not matter. Unknown names get a muted grey (stable per name).
    paper : bool, optional
        Use the paper's bar fills instead of the demo colours.
    """
    canonical = _ALIASES.get(_slug(name))
    if canonical is None:
        return GREYS[zlib.crc32(_slug(name).encode()) % len(GREYS)]
    return (PAPER_FILLS if paper else METHOD_COLORS)[canonical]


def _luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def hatch_color_for(fill: str) -> str:
    """Dark hatch lines, or white lines on dark fills."""
    return HATCH_LIGHT if _luminance(fill) < 0.32 else HATCH_DARK


def _font_family() -> list[str]:
    _mpl.matplotlib()
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for family in ("Inter", "Helvetica Neue", "Arial", "Liberation Sans"):
        if family in available:
            return [family, "DejaVu Sans"]
    return ["DejaVu Sans"]


def _rc() -> dict[str, Any]:
    return {
        "figure.facecolor": "white",
        "figure.dpi": 110,
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.facecolor": "white",
        "axes.edgecolor": "#8C959F",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 22,
        "axes.labelsize": 11,
        "axes.labelpad": 6,
        "grid.color": "#E4E7EB",
        "grid.linewidth": 0.7,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "text.color": INK,
        "font.family": _font_family(),
        "font.size": 11,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "legend.handlelength": 1.6,
        "legend.columnspacing": 1.6,
        "hatch.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "figure.constrained_layout.use": False,
        "mathtext.default": "regular",
    }


def use_style() -> None:
    """Apply the ACORN paper style to matplotlib globally.

    Despined axes, a light grid, readable font sizes and a white figure background,
    so figures also look right when pasted on a dark documentation page. The plotting
    functions of :mod:`acorn.viz` apply this style on their own; call this only to
    style your own matplotlib code the same way.
    """
    _mpl.matplotlib().rcParams.update(_rc())


@contextmanager
def style_context() -> Iterator[None]:
    """Context manager that applies the ACORN paper style to figures built inside it."""
    mpl = _mpl.matplotlib()
    with mpl.rc_context(_rc()):
        yield
