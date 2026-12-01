"""Bar plots: R² per day, seen vs unseen summary, and robustness to perturbations."""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from acorn.viz import _common as c
from acorn.viz import _mpl
from acorn.viz._mpl import finish
from acorn.viz.palette import INK, MUTED, color_for, style_context

__all__ = [
    "plot_error_summary",
    "plot_r2_by_day",
    "plot_r2_by_day_grid",
    "plot_r2_by_session",
    "plot_robustness",
    "plot_robustness_grid",
    "plot_seen_unseen_summary",
]

R2_LABEL = "R² (decoded behaviour)"
ERROR_LABEL = "Pre-LM error rate (lower is better)"


def _ylim(values: list[float], *, floor: float = 0.0, headroom: float = 0.14):
    finite = [v for v in values if np.isfinite(v)]
    lo = min([floor, *finite]) if finite else floor
    hi = max([*finite, 0.05]) if finite else 1.0
    pad = headroom * (hi - lo)
    return (lo - (0.04 * (hi - lo) if lo < 0 else 0.0), hi + pad)


def _draw_r2_bar(ax, x, value, width, fill, *, unseen, clip_below, label):
    """One R² bar. Below ``clip_below`` it is cut there and marked with a triangle.

    A cut bar keeps its true value in the label. Returns ``(shown height, was clipped)``.
    """
    value = float(value)
    clipped = clip_below is not None and np.isfinite(value) and value < clip_below
    shown = float(clip_below) if clipped else value
    bars = c.draw_bar(ax, x, shown, width, fill, unseen=unseen)
    if clipped:
        ax.plot([x], [shown], marker="v", color=INK, markersize=5, linestyle="", zorder=5)
    if label and clipped:
        ax.annotate(
            f"{value:.2f}",
            (x, 0.0),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=MUTED,
        )
    elif label:
        c.bar_labels(ax, bars)
    return shown, clipped


def _clip_handle(clip_below):
    from matplotlib.lines import Line2D

    return Line2D(
        [],
        [],
        marker="v",
        linestyle="",
        color=INK,
        markersize=6,
        label=f"Clipped: R² below {clip_below:g}".replace("-", "−"),
    )


def plot_r2_by_day(
    results: Any,
    dataset_key: str | None = None,
    *,
    ax: Any = None,
    title: str | None = None,
    value_labels: bool = True,
    clip_below: float | None = None,
    legend: bool = True,
    include_seen: bool = True,
):
    """R² for each recording day of one dataset, for one or more methods.

    The seen-day test set comes first (solid bars), then one hatched bar per unseen
    day, separated by a divider labelled "seen day | unseen days". The plot draws no mean
    bar or line (neither an all-days mean nor a last-day value), only per-day bars.

    Parameters
    ----------
    results : TrainResult, dict, or dict[str, TrainResult | dict]
        One result (labelled "ACORN") or ``{method name: result}``. A plain
        metrics dict (``result.metrics``) works in place of a ``TrainResult``.
    dataset_key : str, optional
        Dataset to plot (``"iw_j"``, ``"IW-J"``, ...). Optional when the results hold one.
    ax : matplotlib.axes.Axes, optional
        Draw into this axes instead of a new figure.
    title : str, optional
        Defaults to ``"<dataset>: R² on seen and unseen days"``.
    value_labels : bool, optional
        Write the R² above each bar when there are few bars.
    clip_below : float, optional
        Cut bars lower than this R² (the paper clips its tables at -1) and mark them with a
        triangle, so one strongly negative day does not squash the other bars.
    legend : bool, optional
        Draw the legend below the axes (default). Turn off to share one legend over a grid
        of panels, as :func:`plot_r2_by_day_grid` does.
    include_seen : bool, optional
        Draw the seen day (session 1) first. Set ``False`` to draw only the unseen days, in
        recording order, without the divider; ticks still carry the session numbers.

    Returns
    -------
    matplotlib.figure.Figure
    """
    methods = c.named(results)
    rows = {m: c.dataset_row(c.as_metrics(r), dataset_key) for m, r in methods.items()}
    days = sorted({d for row in rows.values() for d, _ in c.unseen_days(row)})
    n_m = len(methods)
    gap = 0.45
    seen_x = 0.0
    first_unseen = 1.0 + gap if include_seen else 0.0
    unseen_x = {d: first_unseen + i for i, d in enumerate(days)}
    width = 0.8 / n_m
    offsets = (np.arange(n_m) - (n_m - 1) / 2) * width
    label = c.paper_name(dataset_key) if dataset_key else ""
    if not label:
        label = c.paper_name(next(iter(c.per_dataset(c.as_metrics(next(iter(methods.values())))))))
    n_bars = n_m * (int(include_seen) + len(days))

    with style_context():
        created = ax is None
        fig, ax = c.new_axes(
            ax, (min(4.5 + 0.55 * max(len(days), 2) * max(n_m, 1) ** 0.6, 12), 4.3)
        )
        all_values: list[float] = []
        any_clipped = False
        labels_on = value_labels and n_bars <= 14
        for (name, _), off in zip(methods.items(), offsets, strict=True):
            row = rows[name]
            fill = color_for(name)
            if include_seen:
                shown, cut = _draw_r2_bar(
                    ax,
                    seen_x + off,
                    row["r2_seen_test"],
                    width * 0.92,
                    fill,
                    unseen=False,
                    clip_below=clip_below,
                    label=labels_on,
                )
                all_values.append(shown)
                any_clipped |= cut
            by_day = dict(c.unseen_days(row))
            for d in days:
                if d not in by_day:
                    continue
                shown, cut = _draw_r2_bar(
                    ax,
                    unseen_x[d] + off,
                    by_day[d],
                    width * 0.92,
                    fill,
                    unseen=True,
                    clip_below=clip_below,
                    label=labels_on,
                )
                all_values.append(shown)
                any_clipped |= cut
        ax.axhline(0, color="#8C959F", linewidth=0.8, zorder=2)
        x_right = (max(unseen_x.values()) if days else 1.0) + 0.6
        ticks = [seen_x, *unseen_x.values()] if include_seen else list(unseen_x.values())
        # Number sessions from 1, as in the paper's tables (#1 is the seen day).
        labels = (["1"] if include_seen else []) + [str(int(d) + 1) for d in days]
        ax.set_xticks(*c.thin_ticks(ticks, labels))
        ax.set_xlim(-0.6, x_right)
        ax.set_ylim(*_ylim(all_values))
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Recording day (session #)")
        ax.set_ylabel(R2_LABEL)
        which = "seen and unseen days" if include_seen else "unseen days"
        c.set_title(ax, title or f"{label + ': ' if label else ''}R² on {which}")
        if days and include_seen:
            c.divider_and_labels(ax, 0.5 + gap / 2 + 0.0, -0.6, x_right)
        elif not days:
            ax.text(0.5, 0.5, "no unseen days", transform=ax.transAxes, ha="center", color=MUTED)
        if legend:
            handles = [c.method_patch(m) for m in methods]
            proxies = c.seen_unseen_proxies()
            handles += proxies if include_seen else proxies[1:]
            if any_clipped:
                handles.append(_clip_handle(clip_below))
            c.legend_below(ax, handles, [h.get_label() for h in handles])
        c.finish(fig, created)
    return finish(fig)


def plot_r2_by_day_grid(
    results: Any,
    dataset_keys: list[str] | None = None,
    *,
    ncols: int = 2,
    title: str | None = None,
    clip_below: float | None = None,
    value_labels: bool = False,
    sharey: bool = True,
):
    """R² by recording day for several datasets: a grid with one panel per dataset.

    Each panel is :func:`plot_r2_by_day` (seen-day test solid, unseen days hatched); the
    methods share one legend under the grid.

    Parameters
    ----------
    results : TrainResult, dict, or dict[str, TrainResult | dict]
        One result (labelled "ACORN") or ``{method name: result}``, as for
        :func:`plot_r2_by_day`.
    dataset_keys : list of str, optional
        Datasets to show, in reading order. Defaults to all datasets in the first result.
    ncols : int, optional
        Panels per row (default 2).
    title : str, optional
        Figure title. Defaults to ``"R² on seen and unseen days"``.
    clip_below : float, optional
        Cut bars lower than this R² and mark them with a triangle (see
        :func:`plot_r2_by_day`). The paper clips at -1.
    value_labels : bool, optional
        Write the R² above each bar (off by default: grids have many bars).
    sharey : bool, optional
        Give all panels the same y-axis range so bars compare across datasets (default).

    Returns
    -------
    matplotlib.figure.Figure
    """
    from acorn.data.aliases import normalize_dataset_key

    methods = c.named(results)
    if dataset_keys is None:
        first = c.per_dataset(c.as_metrics(next(iter(methods.values()))))
        keys = [k for k in first if k != "_"]
    else:
        keys = [normalize_dataset_key(k) for k in dataset_keys]
    if not keys:
        raise ValueError("no per-dataset R² metrics found in results")
    ncols = max(1, min(ncols, len(keys)))
    nrows = -(-len(keys) // ncols)
    any_clipped = clip_below is not None and any(
        r2 < clip_below
        for r in methods.values()
        for k in keys
        for r2 in [
            float(c.dataset_row(c.as_metrics(r), k)["r2_seen_test"]),
            *(v for _, v in c.unseen_days(c.dataset_row(c.as_metrics(r), k))),
        ]
    )

    with style_context():
        plt = _mpl.pyplot()
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(6.3 * ncols, 3.9 * nrows + 1.0), squeeze=False
        )
        flat = list(axes.ravel())
        for i, (ax, key) in enumerate(zip(flat, keys, strict=False)):
            plot_r2_by_day(
                results,
                key,
                ax=ax,
                title=c.paper_name(key) or key,
                value_labels=value_labels,
                clip_below=clip_below,
                legend=False,
            )
            if i % ncols:
                ax.set_ylabel("")
        for ax in flat[len(keys) :]:
            ax.set_visible(False)
        if sharey:
            used = flat[: len(keys)]
            low = min(ax.get_ylim()[0] for ax in used)
            high = max(ax.get_ylim()[1] for ax in used)
            for ax in used:
                ax.set_ylim(low, high)
        handles = [c.method_patch(m) for m in methods] + c.seen_unseen_proxies()
        if any_clipped:
            handles.append(_clip_handle(clip_below))
        fig.legend(
            handles,
            [h.get_label() for h in handles],
            loc="lower center",
            ncol=min(len(handles), 5),
            bbox_to_anchor=(0.5, 0.0),
        )
        fig.suptitle(
            title or "R² on seen and unseen days",
            x=0.01,
            ha="left",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=(0, 0.07 if nrows == 1 else 0.05, 1, 0.97))
    return finish(fig)


def plot_seen_unseen_summary(
    results: Any,
    *,
    dataset_keys: list[str] | None = None,
    ax: Any = None,
    title: str | None = None,
    value_labels: bool = True,
    clip_below: float | None = None,
):
    """Seen-day test R² next to the mean unseen-day R² for every dataset.

    Each method contributes a solid bar (seen-day test set) and a hatched bar
    (mean over the unseen days) in its own colour, grouped by dataset.

    Parameters
    ----------
    results : TrainResult, dict, or dict[str, TrainResult | dict]
        One result (labelled "ACORN") or ``{method name: result}``.
    dataset_keys : list of str, optional
        Datasets to show, in order. Defaults to all datasets in the results.
    ax : matplotlib.axes.Axes, optional
    title : str, optional
    value_labels : bool, optional
    clip_below : float, optional
        Cut bars lower than this R² (the paper clips at -1) and mark them with a triangle,
        so one strongly negative mean does not squash the other bars. The label keeps the
        true value.

    Returns
    -------
    matplotlib.figure.Figure
    """
    methods = c.named(results)
    all_rows = {m: c.per_dataset(c.as_metrics(r)) for m, r in methods.items()}
    if dataset_keys is None:
        keys: list[str] = []
        for rows in all_rows.values():
            keys += [k for k in rows if k not in keys]
    else:
        from acorn.data.aliases import normalize_dataset_key

        keys = [normalize_dataset_key(k) for k in dataset_keys]
    if not keys:
        raise ValueError("no per-dataset R² metrics found in results")
    any_clipped = False
    n_m = len(methods)
    group_w = 0.84
    slot = group_w / n_m
    bar_w = slot / 2

    with style_context():
        created = ax is None
        fig, ax = c.new_axes(ax, (min(3.2 + 1.6 * len(keys) * max(n_m, 1) ** 0.5, 13), 4.3))
        values: list[float] = []
        for gi, key in enumerate(keys):
            for mi, (name, _) in enumerate(methods.items()):
                row = all_rows[name].get(key)
                if row is None:
                    continue
                fill = color_for(name)
                x0 = gi - group_w / 2 + slot * mi + bar_w / 2
                seen = float(row["r2_seen_test"])
                mean_unseen = row.get("r2_mean_unseen", float("nan"))
                mean_unseen = float(mean_unseen) if mean_unseen is not None else float("nan")
                shown, cut = _draw_r2_bar(
                    ax,
                    x0,
                    seen,
                    bar_w * 0.94,
                    fill,
                    unseen=False,
                    clip_below=clip_below,
                    label=value_labels,
                )
                values.append(shown)
                any_clipped |= cut
                if np.isfinite(mean_unseen):
                    shown, cut = _draw_r2_bar(
                        ax,
                        x0 + bar_w,
                        mean_unseen,
                        bar_w * 0.94,
                        fill,
                        unseen=True,
                        clip_below=clip_below,
                        label=value_labels,
                    )
                    values.append(shown)
                    any_clipped |= cut
        ax.axhline(0, color="#8C959F", linewidth=0.8, zorder=2)
        ax.set_xticks(range(len(keys)), [c.paper_name(k) for k in keys])
        pad = max(0.0, (2 - len(keys)) / 2)
        ax.set_xlim(-0.6 - pad, len(keys) - 0.4 + pad)
        ax.set_ylim(*_ylim(values))
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Dataset")
        ax.set_ylabel(R2_LABEL)
        c.set_title(ax, title or "R² on seen-day test vs unseen days")
        handles = [c.method_patch(m) for m in methods]
        handles += c.seen_unseen_proxies()
        if any_clipped:
            handles.append(_clip_handle(clip_below))
        c.legend_below(ax, handles, [h.get_label() for h in handles])
        c.finish(fig, created)
    return finish(fig)


def plot_r2_by_session(
    results: Any,
    *,
    dataset_keys: Sequence[str] | None = None,
    ax: Any = None,
    title: str | None = None,
    value_labels: bool = True,
    clip_below: float | None = None,
    labels: Mapping[str, str] | Sequence[str] | None = None,
):
    """Test-set R² of every session, one group of bars per session and one bar per method.

    For within-session benchmarks such as the Perich sessions, where each dataset is a single
    recording: every bar is the R² on that session's own test set. There are no unseen days,
    so no bar is hatched (use :func:`plot_seen_unseen_summary` when there are).

    Parameters
    ----------
    results : TrainResult, dict, or dict[str, TrainResult | dict]
        One result (labelled "ACORN") or ``{method name: result}``.
    dataset_keys : sequence of str, optional
        Sessions to show, in order (keys or paper names). Defaults to all sessions in the
        results.
    ax : matplotlib.axes.Axes, optional
    title : str, optional
    value_labels : bool, optional
    clip_below : float, optional
        Cut bars lower than this R² and mark them with a triangle (see :func:`plot_robustness`).
    labels : dict[str, str] or sequence of str, optional
        x tick label per session, as a dict keyed by dataset key or as a sequence in the order
        of the sessions shown. The default is the dataset's paper name.

    Returns
    -------
    matplotlib.figure.Figure
    """
    methods = c.named(results)
    all_rows = {m: c.per_dataset(c.as_metrics(r)) for m, r in methods.items()}
    if dataset_keys is None:
        keys: list[str] = []
        for rows in all_rows.values():
            keys += [k for k in rows if k not in keys]
    else:
        from acorn.data.aliases import normalize_dataset_key

        keys = [normalize_dataset_key(str(k)) for k in dataset_keys]
    if not keys:
        raise ValueError("no per-dataset R² metrics found in results")
    if labels is None:
        tick_names: dict[str, str] = {}
    elif isinstance(labels, Mapping):
        from acorn.data.aliases import normalize_dataset_key

        tick_names = {normalize_dataset_key(str(k)): str(v) for k, v in labels.items()}
    else:
        names = [str(v) for v in labels]
        if len(names) != len(keys):
            raise ValueError(f"labels has {len(names)} entries for {len(keys)} sessions")
        tick_names = dict(zip(keys, names, strict=True))
    n_m = len(methods)
    slot = 0.8 / n_m

    with style_context():
        created = ax is None
        fig, ax = c.new_axes(ax, (min(3.2 + 1.5 * len(keys) * max(n_m, 1) ** 0.5, 13), 4.3))
        values: list[float] = []
        any_clipped = False
        for gi, key in enumerate(keys):
            for mi, name in enumerate(methods):
                row = all_rows[name].get(key)
                if row is None or row.get("r2_seen_test") is None:
                    continue
                shown, cut = _draw_r2_bar(
                    ax,
                    gi - 0.4 + slot * (mi + 0.5),
                    float(row["r2_seen_test"]),
                    slot * 0.92,
                    color_for(name),
                    unseen=False,
                    clip_below=clip_below,
                    label=value_labels,
                )
                values.append(shown)
                any_clipped |= cut
        ax.axhline(0, color="#8C959F", linewidth=0.8, zorder=2)
        ax.set_xticks(range(len(keys)), [tick_names.get(k) or c.paper_name(k) or k for k in keys])
        pad = max(0.0, (2 - len(keys)) / 2)
        ax.set_xlim(-0.6 - pad, len(keys) - 0.4 + pad)
        ax.set_ylim(*_ylim(values))
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Session")
        ax.set_ylabel(R2_LABEL)
        c.set_title(ax, title or "Test-set R² per session")
        handles = [c.method_patch(m) for m in methods]
        if any_clipped:
            handles.append(_clip_handle(clip_below))
        c.legend_below(ax, handles, [h.get_label() for h in handles])
        c.finish(fig, created)
    return finish(fig)


_GROUP_TITLES = {"CER": "Handwriting", "PER": "Speech"}


def _is_error_rows(obj: Any) -> bool:
    """True for the output of :func:`acorn.eval.seen_unseen_errors` (``{dataset: row}``)."""
    return (
        isinstance(obj, Mapping)
        and bool(obj)
        and all(isinstance(v, Mapping) and "seen" in v and "unseen" in v for v in obj.values())
    )


def _draw_error_groups(ax, keys, rows, methods, *, value_labels: bool) -> list[float]:
    """Solid (seen-day test) and hatched (unseen days) bars per method, one group per dataset."""
    n_m = len(methods)
    group_w = 0.84
    slot = group_w / n_m
    bar_w = slot / 2
    values: list[float] = []
    for gi, key in enumerate(keys):
        for mi, name in enumerate(methods):
            row = rows[name].get(key)
            if row is None:
                continue
            fill = color_for(name)
            x0 = gi - group_w / 2 + slot * mi + bar_w / 2
            for offset, field, unseen in ((0.0, "seen", False), (bar_w, "unseen", True)):
                value = float(row[field])
                if not np.isfinite(value):
                    continue
                bars = c.draw_bar(ax, x0 + offset, value, bar_w * 0.94, fill, unseen=unseen)
                values.append(value)
                if value_labels:
                    c.bar_labels(ax, bars)
    return values


def plot_error_summary(
    results: Any,
    *,
    n_seen: Mapping[str, int] | None = None,
    dataset_keys: list[str] | None = None,
    ax: Any = None,
    title: str | None = None,
    value_labels: bool = True,
):
    """Pre-LM error on the seen-day test set and on unseen days, per language dataset.

    The language counterpart of :func:`plot_seen_unseen_summary` (the paper's language decoding error before the language model). Each
    method contributes a solid bar (seen-day test set) and a hatched bar (unseen days)
    in its own colour. Handwriting datasets are scored with the character error rate
    (CER) and speech datasets with the phoneme error rate (PER), so they get separate
    panels that share the y axis.

    Parameters
    ----------
    results : TrainResult, dict, or dict[str, TrainResult | dict]
        One language run (labelled "ACORN") or ``{method name: run}``. A dict returned by
        :func:`acorn.eval.seen_unseen_errors` works in place of a run.
    n_seen : dict[str, int], optional
        Override the number of leading seen-day test sentences per dataset key (see
        :func:`acorn.eval.seen_unseen_errors`).
    dataset_keys : list of str, optional
        Datasets to show, in order. Defaults to all datasets in the results.
    ax : matplotlib.axes.Axes, optional
        Draw every dataset into this axes instead of one panel per error metric.
    title : str, optional
    value_labels : bool, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    from acorn.data.aliases import normalize_dataset_key

    methods = {"ACORN": results} if _is_error_rows(results) else c.named(results)
    rows: dict[str, dict[str, dict[str, Any]]] = {}
    for name, res in methods.items():
        if _is_error_rows(res):
            rows[name] = {normalize_dataset_key(str(k)): dict(v) for k, v in res.items()}
        else:
            from acorn.eval.summary import seen_unseen_errors

            rows[name] = seen_unseen_errors(res, n_seen=n_seen)
    if dataset_keys is None:
        keys: list[str] = []
        for r in rows.values():
            keys += [k for k in r if k not in keys]
    else:
        keys = [normalize_dataset_key(k) for k in dataset_keys]
    if not keys:
        raise ValueError("no per-dataset error rates found in results")
    metric_of = {k: next((r[k]["metric"] for r in rows.values() if k in r), "CER") for k in keys}
    groups: dict[str, list[str]] = {}
    for k in keys:
        groups.setdefault(metric_of[k], []).append(k)
    panels = list(groups.items()) if ax is None else [("", keys)]
    n_m = len(methods)
    single = ax is None and len(keys) == 1
    plt = _mpl.pyplot()

    def tick_labels(panel_keys: list[str]) -> list[str]:
        return [f"{c.paper_name(k)}\n({metric_of[k]})" for k in panel_keys]

    with style_context():
        created = ax is None
        if created:
            widths = [max(len(g[1]), 1) for g in panels]
            fig, axes = plt.subplots(
                1,
                len(panels),
                figsize=(
                    4.9 if single else min(1.6 + 2.0 * sum(widths) * max(n_m, 1) ** 0.5, 13),
                    4.6,
                ),
                sharey=True,
                squeeze=False,
                gridspec_kw={"width_ratios": widths},
            )
            axes_list = list(axes[0])
        else:
            fig, axes_list = ax.figure, [ax]
        values: list[float] = []
        for panel_ax, (metric, panel_keys) in zip(axes_list, panels, strict=True):
            values += _draw_error_groups(
                panel_ax, panel_keys, rows, list(methods), value_labels=value_labels
            )
            panel_ax.set_xticks(range(len(panel_keys)), tick_labels(panel_keys))
            pad = 0.0 if single else max(0.0, (2 - len(panel_keys)) / 2)
            panel_ax.set_xlim(-0.6 - pad, len(panel_keys) - 0.4 + pad)
            panel_ax.grid(axis="x", visible=False)
            panel_ax.set_xlabel("Dataset")
            if metric:
                panel_ax.set_title(_GROUP_TITLES.get(metric, metric), loc="left", pad=8)
        top = max([*values, 0.05])
        for panel_ax in axes_list:
            panel_ax.set_ylim(0.0, top * 1.14)
        axes_list[0].set_ylabel(ERROR_LABEL)
        handles = [c.method_patch(m) for m in methods] + c.seen_unseen_proxies()
        heading = title or "Pre-LM error on seen-day test vs unseen days"
        if created and single:
            # One group: a narrow figure, a wrapped title, a legend centred under the axes.
            fig.suptitle(
                textwrap.fill(heading, 40), x=0.01, ha="left", fontsize=13, fontweight="bold"
            )
            fig.tight_layout(rect=(0, 0.17, 1, 0.92))
            box = axes_list[0].get_position()
            fig.legend(
                handles,
                [h.get_label() for h in handles],
                loc="lower center",
                ncol=2,
                bbox_to_anchor=((box.x0 + box.x1) / 2, 0.0),
            )
        elif created:
            fig.suptitle(heading, x=0.01, ha="left", fontsize=13, fontweight="bold")
            fig.tight_layout(rect=(0, 0.1, 1, 1))
            fig.legend(
                handles,
                [h.get_label() for h in handles],
                loc="lower center",
                ncol=min(len(handles), 4),
                bbox_to_anchor=(0.5, 0.0),
            )
        else:
            axes_list[0].set_title(heading, loc="left", pad=14)
            c.legend_below(axes_list[0], handles, [h.get_label() for h in handles])
    return finish(fig)


_CONDITION_KEYS = {
    "clean": "clean",
    "gaussian": "gaussian",
    "noise": "gaussian",
    "pgd": "pgd",
    "adv": "pgd",
    "attack": "pgd",
}


def _condition_label(key: str, scores: Mapping[str, Any], sigma: float | None, eps: float | None):
    if key == "clean":
        return "Clean"
    if key == "gaussian":
        value = scores.get("sigma", sigma)
        return f"Gaussian noise\nσ = {value:g}" if value is not None else "Gaussian noise"
    if key == "pgd":
        value = scores.get("eps", eps)
        return f"PGD attack\nε = {value:g}" if value is not None else "PGD attack"
    return str(key)


def plot_robustness(
    scores: Mapping[str, Mapping[str, Any]],
    *,
    sigma: float | None = None,
    eps: float | None = None,
    ax: Any = None,
    title: str | None = None,
    ylabel: str = R2_LABEL,
    value_labels: bool = True,
    clip_below: float | None = None,
    legend: bool = True,
):
    """R² under clean, Gaussian-noise and PGD-attack conditions, per method.

    Parameters
    ----------
    scores : dict[str, dict]
        ``{method: {"clean": r2, "gaussian": r2, "pgd": r2}}``, e.g. the output of
        :func:`acorn.eval.evaluate_robustness` for each method. ``sigma`` and ``eps``
        entries inside a method's dict label the conditions, and a ``predictions`` entry
        (from ``evaluate_robustness(..., predictions=True)``) is ignored. Other condition
        names are plotted as they are.
    sigma, eps : float, optional
        Gaussian standard deviation and PGD ℓ2 budget used in the condition labels
        when the score dicts do not carry them.
    ax : matplotlib.axes.Axes, optional
    title, ylabel : str, optional
    value_labels : bool, optional
    clip_below : float, optional
        Cut bars lower than this R² (the paper clips at 0 in its Perich robustness plots) and mark them with a
        triangle, so one strongly negative score does not squash the other bars. The label
        keeps the true value.
    legend : bool, optional
        Draw the legend below the axes (default). Turn off to share one legend over a grid
        of panels, as :func:`plot_robustness_grid` does.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from acorn.viz.palette import display_name

    if scores and all(not isinstance(v, Mapping) for v in scores.values()):
        scores = {"ACORN": scores}
    methods = {display_name(str(m)): dict(s) for m, s in scores.items()}
    if not methods:
        raise ValueError("scores is empty")
    conditions: list[str] = []
    for s in methods.values():
        for k in s:
            canon = _CONDITION_KEYS.get(str(k).lower(), str(k))
            if (
                k in ("sigma", "eps", "steps", "dataset", "seed", "predictions")
                or canon in conditions
            ):
                continue
            conditions.append(canon)
    order = [k for k in ("clean", "gaussian", "pgd") if k in conditions]
    conditions = order + [k for k in conditions if k not in order]
    n_m = len(methods)
    slot = 0.8 / n_m

    with style_context():
        created = ax is None
        fig, ax = c.new_axes(ax, (min(3.4 + 1.5 * len(conditions) * max(n_m, 1) ** 0.5, 11), 4.3))
        values: list[float] = []
        any_clipped = False
        for mi, (name, s) in enumerate(methods.items()):
            lookup = {_CONDITION_KEYS.get(str(k).lower(), str(k)): v for k, v in s.items()}
            xs, hs = [], []
            for ci, cond in enumerate(conditions):
                if cond in lookup and lookup[cond] is not None and np.isfinite(float(lookup[cond])):
                    xs.append(ci - 0.4 + slot * (mi + 0.5))
                    hs.append(float(lookup[cond]))
            if clip_below is None:
                bars = c.draw_bar(ax, xs, hs, slot * 0.92, color_for(name), unseen=False)
                values += hs
                if value_labels:
                    c.bar_labels(ax, bars)
            else:
                for x, h in zip(xs, hs, strict=True):
                    shown, cut = _draw_r2_bar(
                        ax,
                        x,
                        h,
                        slot * 0.92,
                        color_for(name),
                        unseen=False,
                        clip_below=clip_below,
                        label=value_labels,
                    )
                    values.append(shown)
                    any_clipped |= cut
        labels = [_condition_label(k, next(iter(methods.values())), sigma, eps) for k in conditions]
        # use per-method sigma/eps when every method agrees, else the first method's
        ax.set_xticks(range(len(conditions)), labels)
        ax.set_xlim(-0.55, len(conditions) - 0.45)
        ax.axhline(0, color="#8C959F", linewidth=0.8, zorder=2)
        ax.set_ylim(*_ylim(values))
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Input condition")
        ax.set_ylabel(ylabel)
        ax.set_title(title or "Robustness to noise and adversarial attack", loc="left", pad=14)
        if legend:
            handles = [c.method_patch(m) for m in methods]
            if any_clipped:
                handles.append(_clip_handle(clip_below))
            c.legend_below(ax, handles, [h.get_label() for h in handles])
        c.finish(fig, created)
    return finish(fig)


def plot_robustness_grid(
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    dataset_keys: Sequence[str] | None = None,
    conditions: Sequence[str] = ("clean", "gaussian", "pgd"),
    labels: Mapping[str, str] | None = None,
    ncols: int = 2,
    title: str | None = None,
    clip_below: float | None = None,
    value_labels: bool = True,
    sharey: bool = True,
):
    """R² under clean, noisy and attacked input for several methods and datasets, one panel each.

    Each panel is :func:`plot_robustness` for one dataset (for example one Perich session):
    one group of bars per condition and one bar per method. The panels share the y-axis and one
    legend under the grid. Pass ``conditions=("clean",)`` to compare the methods on clean input
    only.

    Parameters
    ----------
    scores : dict[str, dict[str, dict]]
        ``{method: {dataset key: scores}}`` where ``scores`` is the output of
        :func:`acorn.eval.evaluate_robustness` for that method on that dataset (a dict with
        ``clean``, ``gaussian``, ``pgd`` and, optionally, ``sigma`` and ``eps``).
    dataset_keys : list of str, optional
        Datasets to show, in reading order (keys or paper names). Defaults to all datasets
        in the scores, in order of appearance.
    conditions : sequence of str, optional
        Which conditions to draw, from ``"clean"``, ``"gaussian"`` and ``"pgd"``.
    labels : dict[str, str], optional
        Panel title per dataset key (default: the dataset's paper name).
    ncols : int, optional
        Panels per row (default 2).
    title : str, optional
        Figure title.
    clip_below : float, optional
        Cut bars lower than this R² and mark them with a triangle (see :func:`plot_robustness`).
    value_labels : bool, optional
        Write the R² above each bar.
    sharey : bool, optional
        Give all panels the same y-axis range (default).

    Returns
    -------
    matplotlib.figure.Figure
    """
    from acorn.data.aliases import normalize_dataset_key
    from acorn.viz.palette import display_name

    methods = {
        display_name(str(m)): {normalize_dataset_key(str(k)): v for k, v in rows.items()}
        for m, rows in scores.items()
    }
    if not methods:
        raise ValueError("scores is empty")
    if dataset_keys is None:
        keys: list[str] = []
        for rows in methods.values():
            keys += [k for k in rows if k not in keys]
    else:
        keys = [normalize_dataset_key(str(k)) for k in dataset_keys]
    if not keys:
        raise ValueError("scores holds no datasets")
    wanted = [_CONDITION_KEYS.get(str(cn).lower(), str(cn)) for cn in conditions]
    labels = {normalize_dataset_key(str(k)): v for k, v in dict(labels or {}).items()}
    ncols = max(1, min(int(ncols), len(keys)))
    nrows = -(-len(keys) // ncols)

    with style_context():
        plt = _mpl.pyplot()
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(1.7 + 1.2 * max(len(wanted), 2) + 0.4 * len(methods), 3.9 * nrows + 1.0)
            if ncols == 1
            else ((1.5 + 1.15 * len(wanted)) * ncols, 3.9 * nrows + 1.0),
            squeeze=False,
        )
        flat = list(axes.ravel())
        any_clipped = False
        for i, (ax, key) in enumerate(zip(flat, keys, strict=False)):
            panel: dict[str, dict[str, Any]] = {}
            for name, rows in methods.items():
                row = rows.get(key)
                if row is None:
                    continue
                canon = {_CONDITION_KEYS.get(str(k).lower(), str(k)): v for k, v in row.items()}
                entry = {cn: canon[cn] for cn in wanted if canon.get(cn) is not None}
                entry.update({k: canon[k] for k in ("sigma", "eps") if canon.get(k) is not None})
                panel[name] = entry
                if clip_below is not None:
                    any_clipped |= any(
                        np.isfinite(float(entry[cn])) and float(entry[cn]) < clip_below
                        for cn in wanted
                        if cn in entry
                    )
            plot_robustness(
                panel,
                ax=ax,
                title=labels.get(key) or c.paper_name(key) or key,
                value_labels=value_labels,
                clip_below=clip_below,
                legend=False,
            )
            if i % ncols:
                ax.set_ylabel("")
            if i + ncols < len(keys):
                ax.set_xlabel("")
        for ax in flat[len(keys) :]:
            ax.set_visible(False)
        if sharey:
            used = flat[: len(keys)]
            low = min(ax.get_ylim()[0] for ax in used)
            high = max(ax.get_ylim()[1] for ax in used)
            for ax in used:
                ax.set_ylim(low, high)
        handles = [c.method_patch(m) for m in methods]
        if any_clipped:
            handles.append(_clip_handle(clip_below))
        fig.legend(
            handles,
            [h.get_label() for h in handles],
            loc="lower center",
            ncol=min(len(handles), 5),
            bbox_to_anchor=(0.5, 0.0),
        )
        fig.suptitle(
            title or "Robustness to noise and adversarial attack",
            x=0.01,
            ha="left",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=(0, 0.07 if nrows == 1 else 0.05, 1, 0.97))
    return finish(fig)
