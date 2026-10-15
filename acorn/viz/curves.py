"""Line plots: per-sentence error for language datasets and training loss curves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from acorn.viz import _common as c
from acorn.viz._mpl import finish, pyplot
from acorn.viz.palette import MUTED, color_for, display_name, style_context

__all__ = ["plot_error_by_sentence", "plot_training_curves"]

_SEEN_SHADE = "#EDF1F5"


def rolling_mean(values: Sequence[float], window: int) -> np.ndarray:
    """Centred rolling mean with edge padding (same length as ``values``)."""
    x: np.ndarray = np.asarray(values, dtype=float)
    if x.size == 0:
        return x
    k = min(max(int(window), 1), x.size)
    if k < 2:
        return x
    pad = k // 2
    padded = np.pad(x, (pad, k - 1 - pad), mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid")


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def plot_error_by_sentence(
    reports: Any,
    *,
    metric: str | None = None,
    window: int = 21,
    ax: Any = None,
    title: str | None = None,
    ylim: tuple[float, float] | None = None,
):
    """Error of each test sentence, with seen and unseen segments marked.

    Parameters
    ----------
    reports : SentenceErrors, dict, or dict[str, SentenceErrors | dict]
        One report from :func:`acorn.eval.sentence_errors` (labelled "ACORN") or
        ``{method name: report}``. A dict with ``"error"`` (list of per-sentence
        error rates), optionally ``"n_seen"`` and ``"metric"``, also works.
    metric : str, optional
        Axis label (``"CER"``, ``"PER"``, ``"WER"``); defaults to the report's metric.
    window : int, optional
        Rolling-mean window in sentences.
    ax : matplotlib.axes.Axes, optional
    title : str, optional
    ylim : tuple, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    if not isinstance(reports, Mapping) or "error" in reports:
        reports = {"ACORN": reports}
    methods = {display_name(str(k)): v for k, v in reports.items()}
    first = next(iter(methods.values()))
    label = metric or _get(first, "metric") or "Error rate"
    n_seen = _get(first, "n_seen")

    with style_context():
        created = ax is None
        fig, ax = c.new_axes(ax, (9.0, 4.0))
        n_max = 0
        top = 0.0
        for rep in methods.values():
            err = np.asarray(_get(rep, "error"), dtype=float)
            n_max = max(n_max, err.size)
            top = max(top, float(np.nanmax(err)) if err.size else 0.0)
        if n_seen is not None and 0 < n_seen < n_max:
            ax.axvspan(-0.5, n_seen - 0.5, color=_SEEN_SHADE, zorder=0, lw=0)
            ax.axvline(n_seen - 0.5, color=MUTED, linestyle=(0, (3, 3)), linewidth=1.0, zorder=1)
            import matplotlib.transforms as mtransforms

            trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
            for lo, hi, text in (
                (-0.5, n_seen - 0.5, "seen days"),
                (n_seen - 0.5, n_max - 0.5, "unseen days"),
            ):
                ax.text(
                    (lo + hi) / 2,
                    1.02,
                    text,
                    transform=trans,
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    color=MUTED,
                )
        for name, rep in methods.items():
            err = np.asarray(_get(rep, "error"), dtype=float)
            colour = color_for(name)
            x = np.arange(err.size)
            ax.plot(x, err, color=colour, alpha=0.28, lw=0.8, zorder=2)
            ax.plot(x, rolling_mean(err, window), color=colour, lw=2.2, zorder=3, label=name)
        ax.set_xlim(-0.5, n_max - 0.5)
        ax.set_ylim(*(ylim or (0.0, max(top * 1.05, 0.05))))
        ax.set_xlabel("Test sentence index")
        ax.set_ylabel(f"{label} per sentence")
        ax.grid(axis="x", visible=False)
        ax.set_title(title or f"{label} across test sentences", loc="left", pad=22)
        from matplotlib.lines import Line2D

        handles, labels = ax.get_legend_handles_labels()
        handles.append(Line2D([], [], color=MUTED, alpha=0.5, lw=0.9))
        labels.append("each sentence (faint)")
        labels[: len(methods)] = [f"{m} (rolling mean, {window} sentences)" for m in methods]
        c.legend_below(ax, handles, labels, ncol=2)
        c.finish(fig, created)
    return finish(fig)


def _series(history: Sequence[Mapping[str, Any]]) -> dict[str, tuple[list[int], list[float]]]:
    """Training curves found in a history, keyed by panel name."""
    out: dict[str, tuple[list[int], list[float]]] = {}

    def add(name: str, step: int, value: float | None) -> None:
        if value is None or not np.isfinite(value):
            return
        xs, ys = out.setdefault(name, ([], []))
        xs.append(step)
        ys.append(float(value))

    for row in history:
        phase = row.get("phase")
        step = int(row.get("step", 0))
        if phase == "encoder_step":
            losses = row.get("losses") or {}
            if losses:
                add("Contrastive loss (InfoNCE)", step, float(np.mean(list(losses.values()))))
            if row.get("adv") is not None:
                add("Adversarial loss", step, float(row["adv"]))
        elif phase == "ctc_step":
            for key, name in (("ctc", "CTC loss"), ("infonce", "Contrastive loss (InfoNCE)")):
                vals = row.get(key) or {}
                if vals:
                    add(name, step, float(np.mean([float(v) for v in vals.values()])))
    return out


def plot_training_curves(
    history: Any, *, window: int = 51, title: str | None = None, skip: int = 0
):
    """Loss curves from ``TrainResult.history``.

    Motor runs show the contrastive (InfoNCE) loss, and the adversarial loss when the
    run used PGD. Language runs show the CTC and contrastive losses. Raw values are drawn
    faintly under a rolling mean.

    Parameters
    ----------
    history : list[dict] or TrainResult or dict[str, list[dict] | TrainResult]
        A history (``result.history``), a result, or ``{method name: history}`` to
        overlay several runs.
    window : int, optional
        Rolling-mean window in logged steps.
    title : str, optional
    skip : int, optional
        Leave out the first ``skip`` training steps. A loss that starts very high (the CTC
        loss does) otherwise flattens the rest of the curve.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if isinstance(history, Mapping):
        runs: dict[str, Any] = {
            display_name(str(k)): getattr(v, "history", v) for k, v in history.items()
        }
    else:
        runs = {"ACORN": getattr(history, "history", history)}
    series = {name: _series(h) for name, h in runs.items()}
    if skip > 0:
        series = {
            name: {
                panel: (
                    [x for x in xs if x >= skip],
                    [y for x, y in zip(xs, ys, strict=True) if x >= skip],
                )
                for panel, (xs, ys) in s.items()
            }
            for name, s in series.items()
        }
    panels: list[str] = []
    for s in series.values():
        panels += [p for p in s if p not in panels]
    if not panels:
        raise ValueError("history has no training-loss records (expected encoder_step/ctc_step)")
    plt = pyplot()
    with style_context():
        fig, axes = plt.subplots(
            1, len(panels), figsize=(5.2 * len(panels), 4.0), squeeze=False, sharex=False
        )
        for ax, panel in zip(axes[0], panels, strict=True):
            for name, s in series.items():
                if panel not in s:
                    continue
                xs, ys = s[panel]
                colour = color_for(name)
                ax.plot(xs, ys, color=colour, alpha=0.35, lw=0.8)
                ax.plot(xs, rolling_mean(ys, window), color=colour, lw=2.0, label=name)
            ax.set_xlabel("Training step")
            ax.set_ylabel("Loss")
            ax.set_title(panel, loc="left", pad=8)
            ax.grid(axis="x", visible=False)
            from matplotlib.lines import Line2D

            handles, labels = ax.get_legend_handles_labels()
            if len(runs) == 1:
                handles = [Line2D([], [], color=color_for(next(iter(runs))), lw=2.0)]
                labels = [f"rolling mean ({window} steps)"]
            handles.append(Line2D([], [], color=MUTED, alpha=0.5, lw=0.9))
            labels.append("raw")
            ax.legend(handles, labels, loc="upper right")
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
        fig.tight_layout()
    return finish(fig)
