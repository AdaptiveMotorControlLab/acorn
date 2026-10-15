"""Robustness of one model on several datasets: clean, Gaussian noise and PGD bars per dataset."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from acorn.viz import _common as c
from acorn.viz._mpl import finish
from acorn.viz.palette import MUTED, color_for, display_name, style_context

__all__ = ["plot_robustness_by_dataset"]

R2_LABEL = "R² (decoded behaviour)"
_CONDITIONS = (
    ("clean", ("clean",)),
    ("gaussian", ("gaussian", "noise")),
    ("pgd", ("pgd", "adv", "attack")),
)
_TINTS = (0.0, 0.42, 0.68)  # share of white mixed into the method colour (clean, noise, PGD)


def _tint(hex_colour: str, white: float) -> str:
    h = hex_colour.lstrip("#")
    rgb = [int(h[i : i + 2], 16) for i in (0, 2, 4)]
    mixed = [round(v + (255 - v) * white) for v in rgb]
    return "#" + "".join(f"{v:02X}" for v in mixed)


def _pick(row: Mapping[str, Any], names: tuple[str, ...]) -> float:
    for name in names:
        if row.get(name) is not None:
            return float(row[name])
    return float("nan")


def plot_robustness_by_dataset(
    scores: Mapping[str, Mapping[str, Any]],
    *,
    method: str = "ACORN-Multi",
    labels: Mapping[str, str] | None = None,
    ax: Any = None,
    title: str | None = None,
    xlabel: str = "Dataset",
    ylabel: str = R2_LABEL,
    value_labels: bool = True,
):
    """R² of one model under clean, Gaussian-noise and PGD conditions, per dataset.

    Bars are grouped by dataset. The three conditions share the method's colour and differ in
    tint: full colour for clean input, lighter for Gaussian noise, lightest for the PGD attack.

    Parameters
    ----------
    scores : dict[str, dict]
        ``{dataset key: {"clean": r2, "gaussian": r2, "pgd": r2}}``: for each dataset the
        output of :func:`acorn.eval.evaluate_robustness`. ``sigma`` and ``eps`` entries
        label the conditions in the legend.
    method : str, optional
        Method name; sets the colour (default ACORN-Multi).
    labels : dict[str, str], optional
        Tick label per dataset key (default: the dataset's paper name).
    ax : matplotlib.axes.Axes, optional
    title, xlabel, ylabel : str, optional
    value_labels : bool, optional
        Write the R² above each bar.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.patches import Patch

    if not scores:
        raise ValueError("scores is empty")
    keys = list(scores)
    labels = dict(labels or {})
    base = color_for(method)
    sigma = next((s["sigma"] for s in scores.values() if s.get("sigma") is not None), None)
    eps = next((s["eps"] for s in scores.values() if s.get("eps") is not None), None)
    names = (
        "Clean",
        f"Gaussian noise, σ = {sigma:g}" if sigma is not None else "Gaussian noise",
        f"PGD attack, ε = {eps:g}" if eps is not None else "PGD attack",
    )
    slot = 0.8 / len(_CONDITIONS)

    with style_context():
        created = ax is None
        fig, ax = c.new_axes(ax, (min(2.6 + 1.5 * len(keys), 11.0), 4.3))
        values: list[float] = []
        for ci, (_, aliases) in enumerate(_CONDITIONS):
            xs = [gi - 0.4 + slot * (ci + 0.5) for gi in range(len(keys))]
            heights = [_pick(scores[k], aliases) for k in keys]
            finite = [(x, h) for x, h in zip(xs, heights, strict=True) if np.isfinite(h)]
            if not finite:
                continue
            bars = c.draw_bar(
                ax,
                [x for x, _ in finite],
                [h for _, h in finite],
                slot * 0.92,
                _tint(base, _TINTS[ci]),
                unseen=False,
            )
            values += [h for _, h in finite]
            if value_labels:
                c.bar_labels(ax, bars)
        ax.axhline(0, color="#8C959F", linewidth=0.8, zorder=2)
        ax.set_xticks(range(len(keys)), [labels.get(k) or c.paper_name(k) or k for k in keys])
        ax.set_xlim(-0.6, len(keys) - 0.4)
        finite_values = [v for v in values if np.isfinite(v)]
        low = min([0.0, *finite_values]) if finite_values else 0.0
        high = max([*finite_values, 0.05]) if finite_values else 1.0
        ax.set_ylim(low - (0.04 * (high - low) if low < 0 else 0.0), high + 0.14 * (high - low))
        ax.grid(axis="x", visible=False)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(
            title or f"{display_name(method)}: robustness to noise and attack", loc="left", pad=14
        )
        handles = [
            Patch(facecolor=_tint(base, t), edgecolor=MUTED, linewidth=0.5, label=n)
            for t, n in zip(_TINTS, names, strict=True)
        ]
        c.legend_below(ax, handles, [h.get_label() for h in handles])
        c.finish(fig, created)
    return finish(fig)
