"""Decoded behaviour over time: a continuous variable (position, ...) against ground truth."""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from typing import Any

import numpy as np

from acorn.viz._mpl import finish, pyplot
from acorn.viz.palette import (
    GROUND_TRUTH,
    INK,
    METHOD_COLORS,
    MUTED,
    color_for,
    display_name,
    style_context,
)

__all__ = ["plot_decoded_over_time"]


def _column(values: Any, dim: int) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    arr = np.asarray(values, dtype=float)
    return arr[:, dim] if arr.ndim == 2 else arr


def _all_columns(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    arr = np.asarray(values, dtype=float)
    return arr[:, None] if arr.ndim == 1 else arr.reshape(len(arr), -1)


def _r2_all(truth: np.ndarray, pred: np.ndarray) -> float | None:
    """Uniform-average R² over every variable (what ``decoder.score`` and the bars report)."""
    if truth.shape[1] < 2 or pred.shape[1] != truth.shape[1]:
        return None
    from sklearn.metrics import r2_score

    return float(r2_score(truth, pred))


def _r2(truth: np.ndarray, pred: np.ndarray) -> float:
    ss_tot = float(np.sum((truth - truth.mean()) ** 2))
    return 1.0 - float(np.sum((truth - pred) ** 2)) / ss_tot if ss_tot > 0 else float("nan")


def _footnote(fig, text: str) -> float:
    """Small grey note along the bottom edge, wrapped to the figure width.

    Returns the height it takes (inches), so the caller can keep the legend and the
    panels clear of it.
    """
    width_in, height_in = fig.get_size_inches()
    fontsize = 8.0
    chars = max(24, int((width_in - 0.5) / (0.5 * fontsize / 72)))
    wrapped = textwrap.fill(text, chars)
    lines = wrapped.count("\n") + 1
    fig.text(
        0.5,
        0.06 / height_in,
        wrapped,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color=MUTED,
        linespacing=1.25,
    )
    return 0.08 + lines * 1.25 * fontsize / 72


def plot_decoded_over_time(
    truth: Any,
    decoded: Mapping[str, Any],
    *,
    dim: int = 0,
    bin_size: float = 1.0,
    seconds: float | None = None,
    ylabel: str = "behaviour",
    xlabel: str = "Time (s)",
    title: str | None = None,
):
    """Decoded behaviour against the ground truth over time, one row per method.

    The ground truth is drawn near-black, each method in its own colour. Pass one decoded
    trace per method (one wide panel per method), or one per method and condition (for
    example clean input, Gaussian noise and a PGD attack) to get one column per condition,
    each titled with its condition. Every panel states the R² of the plotted variable and,
    when there are several variables, a second line with the R² of all of them together (the
    value of the R² bar charts). Both are computed over the whole decoded test set, not only
    the stretch drawn.

    Parameters
    ----------
    truth : array-like, shape (T,) or (T, d)
        Ground-truth behaviour of the test set.
    decoded : dict
        ``{method: prediction}`` or ``{method: {condition: prediction}}``, each prediction
        of shape ``(T',)`` or ``(T', d)`` with ``T' <= T``: the prediction of bin ``i`` is
        compared with ``truth[i]``. (Windowed decoders may decode only a prefix.)
    dim : int, optional
        Which column to plot when truth and predictions have several (default 0).
    bin_size : float, optional
        Seconds per bin, for the time axis.
    seconds : float, optional
        Show only the first ``seconds`` of the traces (the R² values still use everything
        decoded).
    ylabel : str, optional
        Name and unit of the behaviour, e.g. ``"Position (m)"``.
    xlabel : str, optional
    title : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import offset_copy

    truth_1d = _column(truth, dim)
    truth_all = _all_columns(truth)
    n_vars = truth_all.shape[1]
    if not decoded:
        raise ValueError("decoded is empty")
    nested = all(isinstance(v, Mapping) for v in decoded.values())
    grid = {str(m): (dict(v) if nested else {"Decoded": v}) for m, v in decoded.items()}
    methods = list(grid)
    conditions: list[str] = []
    for conds in grid.values():
        conditions += [c for c in conds if c not in conditions]

    # One trace per method has a single (unnamed) condition: a wide panel and no column title.
    panel_width = 3.9 if nested else 9.5
    plt = pyplot()
    with style_context():
        fig, axes = plt.subplots(
            len(methods),
            len(conditions),
            figsize=(panel_width * len(conditions) + 0.7, 2.05 * len(methods) + 1.3),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        low, high = float(truth_1d.min()), float(truth_1d.max())
        margin = 0.3 * (high - low)
        # Round tick values (not data-derived), computed once and shared by every panel.
        ticks = [
            float(v)
            for v in MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
            if low - margin <= v <= high + margin
        ]
        for r, method in enumerate(methods):
            colour = color_for(method)
            label_colour = colour if display_name(method) in METHOD_COLORS else INK
            for c, condition in enumerate(conditions):
                ax = axes[r][c]
                if condition not in grid[method]:
                    ax.axis("off")
                    continue
                pred = _column(grid[method][condition], dim)
                n = min(len(pred), len(truth_1d))
                shown = n if seconds is None else min(n, int(round(seconds / bin_size)))
                t = np.arange(shown) * bin_size
                ax.plot(t, truth_1d[:shown], color=GROUND_TRUTH, lw=2.4, alpha=0.9, zorder=2)
                ax.plot(t, pred[:shown], color=colour, lw=1.4, zorder=3)
                ax.set_ylim(low - margin, high + 2 * margin)
                ax.set_yticks(ticks)
                ax.grid(axis="x", visible=False)
                ax.text(
                    0.98,
                    0.96,
                    f"R² = {_r2(truth_1d[:n], pred[:n]):.2f}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=9.5,
                    fontweight="bold",
                    color=label_colour,
                    zorder=6,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.9},
                )
                r2_all = _r2_all(truth_all[:n], _all_columns(grid[method][condition])[:n])
                if r2_all is not None:
                    ax.text(
                        0.98,
                        0.96,
                        f"all variables: {r2_all:.2f}",
                        transform=offset_copy(ax.transAxes, fig=fig, y=-16, units="points"),
                        ha="right",
                        va="top",
                        fontsize=8,
                        color=label_colour,
                        zorder=6,
                        bbox={
                            "boxstyle": "round,pad=0.2",
                            "fc": "white",
                            "ec": "none",
                            "alpha": 0.9,
                        },
                    )
                if r == 0 and nested:
                    ax.set_title(condition, loc="center", fontsize=11.5, pad=8)
                if c == 0:
                    ax.set_ylabel(f"{method}\n{ylabel}", color=label_colour, fontweight="bold")
                if r == len(methods) - 1:
                    ax.set_xlabel(xlabel)
        handles = [Line2D([], [], color=GROUND_TRUTH, lw=2.6, label="Ground truth")]
        handles += [
            Line2D([], [], color=color_for(m), lw=2.0, label=f"{m} (decoded)") for m in methods
        ]
        together = "both" if n_vars == 2 else f"all {n_vars}"
        note = (
            "R² over the whole test set, not only the stretch drawn: first the variable "
            f"shown, then {together} variables together (the value in the R² bar charts)."
            if n_vars > 1
            else "R² over the whole test set, not only the stretch drawn."
        )
        foot_in = _footnote(fig, note)
        height_in = fig.get_size_inches()[1]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=len(handles),
            frameon=False,
            bbox_to_anchor=(0.5, foot_in / height_in),
        )
        fig.suptitle(
            title or "Decoded behaviour vs ground truth",
            x=0.01,
            ha="left",
            fontsize=13.5,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=(0, (foot_in + 0.32) / height_in, 1, 0.965))
    return finish(fig)
