"""Language-model effect: error before and after the n-gram and neural language models."""

from __future__ import annotations

from typing import Any

from acorn.viz import _common as c
from acorn.viz import _mpl
from acorn.viz._mpl import finish
from acorn.viz.bars import _draw_error_groups
from acorn.viz.palette import display_name, style_context

__all__ = ["plot_lm_scores"]

_PANEL_TITLES = {"CER": "Character error rate (CER)", "WER": "Word error rate (WER)"}


def plot_lm_scores(
    scores: Any,
    *,
    metrics: tuple[str, ...] = ("CER", "WER"),
    title: str | None = None,
    value_labels: bool = True,
):
    """Error rate before and after the language model, on seen days and on unseen days.

    One panel per metric. Inside a panel there is one group of bars per stage (decoder only,
    n-gram language model, neural language model); each method contributes a solid bar (seen-day
    test set) and a hatched bar (unseen days) in its own colour.

    Parameters
    ----------
    scores : pandas.DataFrame
        The table of :func:`acorn.eval.lm_scores`: a ``Stage`` column, optionally a ``Method``
        column, and ``Seen``/``Unseen`` columns per metric (``Seen CER``, ``Unseen WER``, ...).
    metrics : tuple of str, optional
        Metrics to draw, one panel each (``"CER"`` and/or ``"WER"``).
    title : str, optional
    value_labels : bool, optional
        Write the value above every bar.

    Returns
    -------
    matplotlib.figure.Figure
    """
    frame = scores
    for column in ("Stage", *(f"{g} {m}" for m in metrics for g in ("Seen", "Unseen"))):
        if column not in frame:
            raise ValueError(f"scores has no {column!r} column (see acorn.eval.lm_scores)")
    if "Method" not in frame:
        frame = frame.assign(Method="ACORN")
    stages = list(dict.fromkeys(frame["Stage"]))
    methods = [display_name(str(m)) for m in dict.fromkeys(frame["Method"])]
    plt = _mpl.pyplot()

    def tick(stage: str) -> str:
        return str(stage).replace(" (", "\n(")

    with style_context():
        fig, axes = plt.subplots(
            1,
            len(metrics),
            figsize=(min(3.0 + 2.6 * len(stages) * len(metrics), 13), 4.8),
            squeeze=False,
        )
        for ax, metric in zip(axes[0], metrics, strict=True):
            rows = {
                display_name(str(m)): {
                    row["Stage"]: {
                        "seen": float(row[f"Seen {metric}"]),
                        "unseen": float(row[f"Unseen {metric}"]),
                    }
                    for _, row in part.iterrows()
                }
                for m, part in frame.groupby("Method", sort=False)
            }
            values = _draw_error_groups(ax, stages, rows, methods, value_labels=value_labels)
            ax.set_xticks(range(len(stages)), [tick(s) for s in stages])
            ax.set_xlim(-0.6, len(stages) - 0.4)
            ax.set_ylim(0.0, max([*values, 0.05]) * 1.14)
            ax.grid(axis="x", visible=False)
            ax.set_xlabel("Stage")
            ax.set_ylabel("Error rate (lower is better)")
            ax.set_title(_PANEL_TITLES.get(metric, metric), loc="left", pad=8)
        handles = [c.method_patch(m) for m in methods] + c.seen_unseen_proxies()
        fig.suptitle(
            title or "Error before and after the language model",
            x=0.01,
            ha="left",
            fontsize=13,
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.legend(
            handles,
            [h.get_label() for h in handles],
            loc="lower center",
            ncol=min(len(handles), 4),
            bbox_to_anchor=(0.5, 0.0),
        )
    return finish(fig)
