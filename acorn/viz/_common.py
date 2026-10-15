"""Shared helpers for the plotting functions: result access, legends, annotations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from acorn.utils.legacy import normalize_metrics
from acorn.viz import _mpl
from acorn.viz.palette import (
    GREYS,
    HATCH_DARK,
    MUTED,
    UNSEEN_HATCH,
    color_for,
    display_name,
    hatch_color_for,
)

SEEN_GREY = "#B9BFC7"


def as_metrics(obj: Any) -> dict[str, Any]:
    """Metrics dict of a ``TrainResult`` or of a plain metrics mapping (legacy keys upgraded)."""
    metrics = getattr(obj, "metrics", obj)
    if not isinstance(metrics, Mapping):
        raise TypeError(f"expected a TrainResult or a metrics dict, got {type(obj).__name__}")
    return normalize_metrics(metrics)


def is_single(obj: Any) -> bool:
    """True for one result / metrics dict, False for a ``{method: result}`` mapping."""
    if not isinstance(obj, Mapping):
        return True  # TrainResult (or anything with .metrics)
    return any(k in obj for k in ("per_dataset", "r2_seen_test", "r2_unseen", "mode", "metrics"))


def named(results: Any, default: str = "ACORN") -> dict[str, Any]:
    """Normalize one result or ``{method: result}`` into an ordered ``{label: result}``."""
    if is_single(results):
        return {default: results}
    if not results:
        raise ValueError("results is empty")
    return {display_name(str(k)): v for k, v in results.items()}


def per_dataset(metrics: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-dataset metric rows; a bare single-dataset row is returned under ``"_"``."""
    nested = metrics.get("per_dataset")
    if isinstance(nested, Mapping):
        return {str(k): dict(v) for k, v in nested.items()}
    if "r2_seen_test" in metrics:
        return {"_": dict(metrics)}
    return {}


def dataset_row(metrics: Mapping[str, Any], dataset_key: str | None) -> dict[str, Any]:
    rows = per_dataset(metrics)
    if not rows:
        raise ValueError("no per-dataset R² metrics found (is this a motor run?)")
    if dataset_key is None or "_" in rows:
        if len(rows) == 1:
            return next(iter(rows.values()))
        raise ValueError(f"dataset_key is required; choose one of {sorted(rows)}")
    from acorn.data.aliases import normalize_dataset_key

    key = normalize_dataset_key(dataset_key)
    if key not in rows:
        raise KeyError(f"dataset {dataset_key!r} not in results; available: {sorted(rows)}")
    return rows[key]


def unseen_days(row: Mapping[str, Any]) -> list[tuple[int, float]]:
    """Sorted ``(day index, R²)`` pairs of the unseen days of one dataset row."""
    raw = row.get("r2_unseen") or {}
    return sorted((int(k), float(v)) for k, v in raw.items())


def paper_name(key: str) -> str:
    if key == "_":
        return ""
    from acorn.data.registry import dataset_paper_name

    return dataset_paper_name(key)


def new_axes(ax: Any, figsize: tuple[float, float]):
    """Return ``(fig, ax)``, creating a figure when ``ax`` is None."""
    if ax is not None:
        return ax.figure, ax
    plt = _mpl.pyplot()
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def draw_bar(ax, x, height, width, fill, *, unseen: bool, bottom=0.0):
    """One bar in the shared seen/unseen style (unseen: diagonal hatching)."""
    edge = hatch_color_for(fill) if unseen else HATCH_DARK
    return ax.bar(
        x,
        height,
        width,
        bottom=bottom,
        color=fill,
        edgecolor=edge,
        linewidth=0.7 if unseen else 0.5,
        hatch=UNSEEN_HATCH if unseen else None,
        zorder=3,
    )


def bar_labels(ax, bars, fmt="{:.2f}", size=8.0) -> None:
    for bar in bars:
        h = bar.get_height()
        if not np.isfinite(h):
            continue
        ax.annotate(
            fmt.format(h),
            (bar.get_x() + bar.get_width() / 2, max(h, 0.0)),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=size,
            color=MUTED,
        )


def legend_below(ax, handles, labels, *, ncol: int | None = None, gap_pt: float = 8.0) -> None:
    """Place a legend under the axes, below the x label, so it never covers data.

    The offset is measured in points from the lowest tick label or axis label, so it
    survives a later ``tight_layout``.
    """
    if not handles:
        return
    import matplotlib.transforms as mtransforms

    fig = ax.figure
    if not hasattr(fig.canvas, "get_renderer"):
        # An earlier plotting call detached this figure from pyplot (several axes of one figure
        # filled in turn), which leaves a bare canvas: give it one that can render.
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        FigureCanvasAgg(fig)
    if hasattr(fig, "draw_without_rendering"):
        # Lay out ticks and labels first: before a draw their extents are not where they will be,
        # which put the legend far below an axes that sits in the middle of a larger figure.
        fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    axes_bottom = ax.get_window_extent(renderer).y0
    lowest = axes_bottom
    for artist in (ax.xaxis.label, *ax.get_xticklabels()):
        if not artist.get_visible() or not artist.get_text():
            continue
        lowest = min(lowest, artist.get_window_extent(renderer).y0)
    drop_in = (axes_bottom - lowest) / fig.dpi + gap_pt / 72.0
    transform = ax.transAxes + mtransforms.ScaledTranslation(0, -drop_in, fig.dpi_scale_trans)
    ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        bbox_transform=transform,
        ncol=ncol or min(len(handles), 4),
        borderaxespad=0.0,
    )


def finish(fig, created: bool) -> None:
    """Fit title, labels and the outside legend inside a figure this module created."""
    if created:
        fig.tight_layout()


def seen_unseen_proxies():
    """Grey proxy handles explaining solid (seen) vs hatched (unseen) bars."""
    from matplotlib.patches import Patch

    return [
        Patch(facecolor=SEEN_GREY, edgecolor=HATCH_DARK, linewidth=0.5, label="Seen-day test"),
        Patch(
            facecolor=SEEN_GREY,
            edgecolor=HATCH_DARK,
            linewidth=0.7,
            hatch=UNSEEN_HATCH,
            label="Unseen days",
        ),
    ]


def method_patch(name: str):
    from matplotlib.patches import Patch

    return Patch(facecolor=color_for(name), edgecolor="none", label=name)


def divider_and_labels(ax, x_split: float, x_left: float, x_right: float) -> None:
    """Draw the seen | unseen divider and bracket labels above the axes."""
    import matplotlib.transforms as mtransforms

    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.axvline(x_split, color=MUTED, linestyle=(0, (3, 3)), linewidth=1.0, zorder=2)
    for lo, hi, text in ((x_left, x_split, "seen day"), (x_split, x_right, "unseen days")):
        ax.plot(
            [lo + 0.08, hi - 0.08],
            [1.025, 1.025],
            transform=trans,
            color=MUTED,
            linewidth=1.0,
            clip_on=False,
            solid_capstyle="butt",
        )
        ax.text(
            (lo + hi) / 2,
            1.04,
            text,
            transform=trans,
            ha="center",
            va="bottom",
            fontsize=10,
            color=MUTED,
        )


def set_title(ax, title: str | None) -> None:
    if title:
        ax.set_title(title, loc="left", pad=34)


def thin_ticks(positions: Sequence[float], labels: Sequence[str], max_labels: int = 24):
    n = len(positions)
    if n <= max_labels:
        return list(positions), list(labels)
    step = int(np.ceil(n / max_labels))
    idx = [i for i in range(n) if i % step == 0]
    return [positions[i] for i in idx], [labels[i] for i in idx]


def grey(i: int) -> str:
    return GREYS[i % len(GREYS)]
