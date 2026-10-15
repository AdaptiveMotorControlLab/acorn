"""Raw data view: the neural features of one language trial as a channel-by-time heat map."""

from __future__ import annotations

import textwrap
from typing import Any

import numpy as np

from acorn.viz import _common as c
from acorn.viz._mpl import finish
from acorn.viz.palette import MUTED, style_context

__all__ = ["plot_trial_features"]

# The colour scale ends at this percentile of |activity|: spike counts are heavy-tailed, and the
# 99th percentile (a handful of huge spikes) left most of the image almost white.
_CLIP_PERCENTILE = 95


def plot_trial_features(
    features: Any,
    *,
    label: str | None = None,
    ax: Any = None,
    title: str | None = None,
    colorbar: bool = True,
):
    """Neural features of one trial as a heat map: channels (rows) over time bins (columns).

    Use it to see what a language decoder is given: a long, noisy multichannel recording
    that has to be turned into a much shorter sequence of characters or phonemes.

    Blue marks activity below the feature's average and red above it (a diverging map
    centred on zero). The colour scale is symmetric and stops at the 95th percentile of the
    absolute activity, so that the few large spikes do not wash out the rest of the image;
    anything beyond it takes the darkest colour. Time bins are drawn with smooth
    (anti-aliased) resampling, which keeps sparse spikes visible when a long trial is
    squeezed into fewer pixels than it has bins.

    Parameters
    ----------
    features : array-like of shape (time bins, features)
        One trial, for example ``session.test.features[0]`` of a
        :class:`~acorn.data.SequenceSession`. A torch tensor works too.
    label : str, optional
        What the participant attempted (sentence or phoneme sequence). Shown under the
        title with the number of time bins.
    ax : matplotlib.axes.Axes, optional
        Draw into this axes instead of a new figure.
    title : str, optional
        Defaults to ``"Neural activity of one trial"``.
    colorbar : bool, optional
        Add a colour bar (activity in standard deviations, for z-scored features).

    Returns
    -------
    matplotlib.figure.Figure
    """
    if hasattr(features, "detach"):
        features = features.detach().cpu().numpy()
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.size == 0:
        raise ValueError(f"features must be a non-empty (time bins, features) array, got {x.shape}")
    limit = float(np.nanpercentile(np.abs(x), _CLIP_PERCENTILE)) or 1.0

    with style_context():
        created = ax is None
        fig, ax = c.new_axes(ax, (7.2, 3.6))
        image = ax.imshow(
            x.T,
            aspect="auto",
            interpolation="antialiased",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
        )
        ax.set_xlabel("Time bin")
        ax.set_ylabel("Neural feature (channel)")
        ax.grid(False)
        subtitle = f"{x.shape[0]} time bins, {x.shape[1]} features"
        if label:
            subtitle = f"{textwrap.shorten(str(label), width=64, placeholder='...')}  ·  {subtitle}"
        ax.set_title(title or "Neural activity of one trial", loc="left", pad=22)
        ax.text(
            0.0,
            1.015,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            color=MUTED,
        )
        if colorbar:
            bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
            bar.set_label("Activity (z-scored)")
            bar.outline.set_visible(False)
        c.finish(fig, created)
    return finish(fig)
