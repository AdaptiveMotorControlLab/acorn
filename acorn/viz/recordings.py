"""Raw data view: neural activity and behaviour of one or more recordings, side by side."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from acorn.viz._mpl import finish, pyplot
from acorn.viz.palette import GROUND_TRUTH, MUTED, style_context

__all__ = ["plot_recordings"]


def _to_numpy(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=float)


def plot_recordings(
    recordings: Mapping[str, tuple[Any, Any]],
    *,
    bin_size: float = 0.05,
    seconds: float | None = 15.0,
    channels: Sequence[int] | None = None,
    channel_names: Sequence[str] | None = None,
    neural_label: str = "Electrode",
    behaviour_label: str = "EMG (a.u.)",
    title: str | None = None,
):
    """Neural activity (top) and behaviour (bottom) of one or more recordings, side by side.

    Use it to see what a decoder is given and asked for: a grid of spike counts per electrode
    and time bin, and the behaviour recorded at the same time. Put a seen day next to a later
    day to see how the same electrodes report a different picture across days. Every column is
    one recording; all columns share the colour scale and the behaviour axis, and each raster has
    its own neuron axis, so recordings with different numbers of neurons all fill their panel.

    Parameters
    ----------
    recordings : dict[str, (array-like, array-like)]
        ``{column title: (x, y)}`` with neural bins ``x`` of shape ``(T, n_units)`` and
        behaviour ``y`` of shape ``(T, n_labels)``, for example the output of
        :func:`acorn.eval.load_eval_data`. Torch tensors work too.
    bin_size : float, optional
        Seconds per time bin, for the time axis (macaque datasets: 0.05).
    seconds : float, optional
        Show the first ``seconds`` of every recording (default 15; ``None`` shows everything).
    channels : sequence of int, optional
        Behaviour dimensions to draw, in order (default: all of them).
    channel_names : sequence of str, optional
        Names of all behaviour dimensions, indexed like ``y``'s columns (default: 1, 2, ...).
    neural_label, behaviour_label : str, optional
        Axis labels, with units.
    title : str, optional
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if not recordings:
        raise ValueError("recordings is empty")
    data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, pair in recordings.items():
        x, y = (_to_numpy(v) for v in pair)
        if x.ndim != 2 or y.ndim != 2 or x.size == 0:
            raise ValueError(
                f"{name!r}: x must be (time bins, units) and y (time bins, labels), "
                f"got {x.shape} and {y.shape}"
            )
        n = min(len(x), len(y))
        if seconds is not None:
            n = min(n, max(int(round(seconds / bin_size)), 2))
        data[str(name)] = (x[:n], y[:n])
    n_labels = min(y.shape[1] for _, y in data.values())
    picked = list(range(n_labels)) if channels is None else [int(c) for c in channels]
    if not picked or max(picked) >= n_labels:
        raise ValueError(f"channels {picked} do not fit behaviour with {n_labels} dimensions")
    names = [
        str(channel_names[i])
        if channel_names is not None and i < len(channel_names)
        else str(i + 1)
        for i in picked
    ]
    top = max(float(np.nanpercentile(x, 99.5)) for x, _ in data.values()) or 1.0
    span = max(float(np.nanmax(y[:, picked]) - np.nanmin(y[:, picked])) for _, y in data.values())
    step = 1.15 * (span or 1.0)

    plt = pyplot()
    from matplotlib.ticker import MaxNLocator

    n_cols = len(data)
    with style_context():
        fig = plt.figure(figsize=(4.6 * n_cols + 1.0, 2.2 + 0.42 * len(picked) + 1.4))
        grid = fig.add_gridspec(
            2,
            n_cols + 1,
            width_ratios=[*([1.0] * n_cols), 0.04],
            height_ratios=[1.6, 0.42 * len(picked) + 0.6],
            hspace=0.16,
            wspace=0.12,
        )
        image = None
        first_trace = None
        for col, (name, (x, y)) in enumerate(data.items()):
            seconds_shown = len(x) * bin_size
            heat = fig.add_subplot(grid[0, col])
            image = heat.imshow(
                x.T,
                aspect="auto",
                interpolation="nearest",
                cmap="Greys",
                vmin=0.0,
                vmax=top,
                extent=(0.0, seconds_shown, x.shape[1] + 0.5, 0.5),
            )
            heat.grid(False)
            heat.set_xticks([])
            heat.set_title(name, loc="left", pad=8)
            # Recordings differ in their number of units: every raster has its own neuron axis, so
            # it fills the panel (rows 1..n_units, with its own ticks), not a share of the largest one.
            heat.yaxis.set_major_locator(MaxNLocator(integer=True))
            if col == 0:
                heat.set_ylabel(neural_label)

            trace = fig.add_subplot(grid[1, col], sharey=first_trace)
            for row, dim in enumerate(picked):
                trace.plot(
                    np.arange(len(y)) * bin_size,
                    y[:, dim] + row * step,
                    color=GROUND_TRUTH,
                    lw=1.0,
                )
            trace.set_xlim(0.0, seconds_shown)
            trace.set_yticks([row * step for row in range(len(picked))], names, fontsize=8.5)
            trace.set_ylim(-0.35 * step, (len(picked) - 0.2) * step)
            trace.grid(axis="y", visible=False)
            trace.set_xlabel("Time (s)")
            if col == 0:
                trace.set_ylabel(behaviour_label)
                first_trace = trace
            else:
                trace.tick_params(labelleft=False)
        cax = fig.add_subplot(grid[0, n_cols])
        bar = fig.colorbar(image, cax=cax)
        bar.set_label("Spikes per bin", color=MUTED)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0)
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", y=0.99)
        fig.subplots_adjust(top=0.88 if title else 0.92, bottom=0.14)
    return finish(fig)
