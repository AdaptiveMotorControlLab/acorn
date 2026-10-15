"""Lazy matplotlib access with a friendly error (matplotlib is an optional extra)."""

from __future__ import annotations

from typing import Any

_HINT = 'matplotlib is required for acorn.viz. Install it with: pip install "acorn[plot]"'


def pyplot() -> Any:
    """Return ``matplotlib.pyplot`` or raise an ``ImportError`` that names the extra."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised only without matplotlib
        raise ImportError(_HINT) from exc
    return plt


def matplotlib() -> Any:
    """Return the ``matplotlib`` module or raise a friendly ``ImportError``."""
    try:
        import matplotlib as mpl
    except ImportError as exc:  # pragma: no cover
        raise ImportError(_HINT) from exc
    return mpl


def finish(fig: Any) -> Any:
    """Detach ``fig`` from pyplot and return it.

    Jupyter then shows the figure exactly once when the call is the last line of
    a cell, instead of once from the inline backend and once more from the
    returned value. ``fig.savefig(...)`` still works; in a script, use
    ``fig.savefig`` or ``display(fig)`` instead of ``plt.show()``.
    """
    pyplot().close(fig)
    return fig
