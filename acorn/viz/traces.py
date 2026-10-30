"""Decoded behaviour versus ground truth: reach trajectories and EMG / force traces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from acorn.viz import _common as c
from acorn.viz._mpl import finish, pyplot
from acorn.viz.decoded import _footnote
from acorn.viz.palette import GROUND_TRUTH, color_for, style_context

__all__ = ["plot_traces"]

REACH_N_SHOW = 8
COM_N_SHOW = 48


def _plots_of(obj: Any) -> Mapping[str, Any]:
    plots = getattr(obj, "plots", obj)
    if not isinstance(plots, Mapping):
        raise TypeError(f"expected a TrainResult or a plots dict, got {type(obj).__name__}")
    return plots


def _payload(obj: Any, dataset_key: str | None) -> dict[str, Any]:
    plots = _plots_of(obj)
    if "manifest" in plots and ("seen" in plots or "unseen" in plots):
        return dict(plots)
    candidates = {k: v for k, v in plots.items() if k != "export" and isinstance(v, Mapping)}
    if dataset_key is None:
        if len(candidates) != 1:
            raise ValueError(f"dataset_key is required; choose one of {sorted(candidates)}")
        return dict(next(iter(candidates.values())))
    from acorn.data.aliases import normalize_dataset_key

    key = normalize_dataset_key(dataset_key)
    if key not in candidates:
        raise ValueError(
            f"no trace payload for {dataset_key!r}: available {sorted(candidates)}. "
            "Trace payloads exist for the macaque datasets (IW-J, CO-M, RT-M, PG-P) only."
        )
    return dict(candidates[key])


def _trials(day: Mapping[str, Any], *fields: str) -> list[np.ndarray]:
    for field in fields:
        raw = day.get(field)
        if raw is None:
            continue
        if isinstance(raw, np.ndarray):
            items = [raw[i] for i in range(raw.shape[0])]
        else:
            items = list(raw)
        if items:
            return [np.asarray(x, dtype=float) for x in items]
    return []


def _scalar(day: Mapping[str, Any], key: str, default: float = float("nan")) -> float:
    value = day.get(key)
    return float(np.asarray(value)) if value is not None else default


def _day_title(manifest: Mapping[str, Any], tag: str) -> str:
    """``Seen day (session 1)`` / ``Unseen day (session 20)``, numbered from 1 within the dataset."""
    idx = manifest.get("seen_idx") if tag == "seen" else manifest.get("unseen_idx")
    label = "Seen day" if tag == "seen" else "Unseen day"
    # The manifest indices are 0-based; sessions are numbered from 1, as in the paper's tables.
    return f"{label} (session {int(idx) + 1})" if idx is not None else label


def _resolve_channels(manifest: Mapping[str, Any], channels) -> tuple[list[int], list[str]]:
    """Label indices and display names of the EMG channels to draw."""
    names = [str(n) for n in manifest.get("label_names") or []]
    short = [n.removeprefix("EMG_") for n in names]
    if channels is None:
        idx = [int(i) for i in (manifest.get("plot_channel_indices") or [0])]
        shown = list(
            manifest.get("plot_channel_display") or [short[i] if short else str(i) for i in idx]
        )
        return idx, [str(s) for s in shown]
    idx, shown = [], []
    for ch in channels:
        if isinstance(ch, (int, np.integer)):
            i = int(ch)
        else:
            wanted = str(ch).removeprefix("EMG_").lower()
            matches = [j for j, n in enumerate(short) if n.lower() == wanted]
            if not matches:
                raise ValueError(f"unknown channel {ch!r}; available: {short or 'none recorded'}")
            i = matches[0]
        idx.append(i)
        shown.append(short[i] if i < len(short) else str(i))
    return idx, shown


def _median_error_trial(actuals, preds, start: int, length: int) -> int:
    """Index of the trial whose squared error (all channels, shown window) is the median.

    Trials shorter than half the median trial length (for example one cut by the
    train/test split) are not candidates.
    """
    typical = float(np.median([len(a) for a in actuals])) if len(actuals) else 0.0
    errors = []
    for i, (a, p) in enumerate(zip(actuals, preds, strict=False)):
        n = min(len(a), len(p), start + length) - start
        if n >= 2 and len(a) >= 0.5 * typical and a.shape[1] == p.shape[1]:
            errors.append((float(np.mean((a[start : start + n] - p[start : start + n]) ** 2)), i))
    if not errors:
        return 0
    errors.sort()
    return errors[(len(errors) - 1) // 2][1]


def _n_variables(payload: Mapping[str, Any]) -> int:
    """Number of behaviour variables the R² of this payload averages over."""
    for tag in ("seen", "unseen"):
        trials = _trials(
            payload.get(tag) or {},
            "pred_trials",
            "all_pred_trials",
            "actual_trials",
            "all_actual_trials",
        )
        if trials and trials[0].ndim == 2:
            return int(trials[0].shape[1])
    return 0


def _r2_footnote(n_variables: int, shown: str) -> str:
    """Footnote saying what the printed R² covers, as opposed to the traces drawn."""
    scope = f"each day and all {n_variables} variables" if n_variables > 1 else "each day"
    return f"R² over the whole test set of {scope}; the traces show {shown}."


def _r2_note(ax, entries: list[tuple[str, float]], *, above: bool = False) -> None:
    """Write ``<method> R² = x`` per method: under the panel title or in its lower corner."""
    entries = [(n, r) for n, r in entries if np.isfinite(r)]
    for i, (name, r2) in enumerate(entries):
        if above:
            xy, ha, va = (0.5, 1.02 + 0.075 * (len(entries) - 1 - i)), "center", "bottom"
        else:
            xy, ha, va = (0.97, 0.03 + 0.08 * (len(entries) - 1 - i)), "right", "bottom"
        ax.text(
            *xy,
            f"{name}  R² = {r2:.2f}",
            transform=ax.transAxes,
            ha=ha,
            va=va,
            fontsize=9,
            color=color_for(name),
            fontweight="bold",
        )


def _closest_trial(actuals, preds, indices: list[int], dims: list[int]) -> list[int]:
    best, best_err = None, float("inf")
    for i in indices:
        if i >= len(preds) or i >= len(actuals):
            continue
        a, p = actuals[i], preds[i]
        n = min(len(a), len(p))
        if n < 2 or a.shape[1] <= max(dims) or p.shape[1] <= max(dims):
            continue
        err = float(np.mean((a[:n, dims] - p[:n, dims]) ** 2))
        if err < best_err:
            best, best_err = i, err
    return [best] if best is not None else indices[:1]


def _reach_indices(tag, day, actuals, preds, dataset_key: str, dims, n_trials):
    if n_trials is not None:
        return list(range(min(n_trials, len(actuals))))
    if dataset_key == "rt_m":
        from acorn.eval.plot_config import RTM_TRIAL_INDICES

        raw = day.get("plot_trial_indices")
        if raw is None:
            raw = RTM_TRIAL_INDICES.get(tag, ())
        idx = [int(v) for v in np.asarray(raw).reshape(-1) if 0 <= int(v) < len(actuals)]
        return _closest_trial(actuals, preds, idx, dims) if idx else [0]
    cap = COM_N_SHOW if dataset_key == "co_m" else REACH_N_SHOW
    return list(range(min(cap, len(actuals))))


def _plot_reach(methods, payloads, manifest, fig_title, n_trials, units, r2_notes=True):
    plt = pyplot()
    dims = [int(d) for d in (manifest.get("pos_dims") or [0, 1])]
    key = str(manifest.get("dataset_key") or "")
    rows = ["Ground truth", *methods]
    fig, axes = plt.subplots(
        len(rows),
        2,
        figsize=(6.4, 3.05 * len(rows) + 0.6),
        squeeze=False,
    )
    gt_points: list[np.ndarray] = []
    for col, tag in enumerate(("seen", "unseen")):
        gt_day = payloads[methods[0]].get(tag) or {}
        gt_all = _trials(gt_day, "all_actual_trials", "actual_trials")
        if key == "rt_m":
            gt_all = _trials(gt_day, "actual_trials", "all_actual_trials")
        for r, name in enumerate(rows):
            ax = axes[r][col]
            day = gt_day if name == "Ground truth" else (payloads[name].get(tag) or {})
            if name == "Ground truth":
                trials = gt_all
                preds = []
            elif key == "rt_m":
                trials = _trials(day, "actual_trials", "all_actual_trials")
                preds = _trials(day, "pred_trials", "all_pred_trials")
            else:
                trials = _trials(day, "all_actual_trials", "actual_trials")
                preds = _trials(day, "all_pred_trials", "pred_trials")
            idx = _reach_indices(tag, day, trials, preds, key, dims, n_trials)
            for i in idx:
                a = trials[i]
                if a.ndim != 2 or a.shape[1] <= max(dims):
                    continue
                if name == "Ground truth":
                    gt_points.append(a[:, dims])
                    ax.plot(a[:, dims[0]], a[:, dims[1]], color=GROUND_TRUTH, alpha=0.55, lw=0.9)
                elif i < len(preds) and preds[i].ndim == 2 and preds[i].shape[1] > max(dims):
                    p = preds[i]
                    ax.plot(p[:, dims[0]], p[:, dims[1]], color=color_for(name), alpha=0.7, lw=0.9)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(False)
            ax.tick_params(length=0, labelleft=False, labelbottom=False)
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
            if name != "Ground truth" and r2_notes:
                _r2_note(ax, [(name, _scalar(day, "r2_overall"))], above=True)
            if r == 0:
                ax.set_title(_day_title(manifest, tag), loc="center", fontsize=12, pad=8)
            if col == 0:
                ax.set_ylabel(
                    f"{name}\ny ({units})",
                    color=GROUND_TRUTH if not r else color_for(name),
                    fontweight="bold",
                )
            if r == len(rows) - 1:
                ax.set_xlabel(f"x ({units})")
    if gt_points:
        # One scale for every panel, set by the ground truth, so predictions are comparable.
        pts = np.concatenate(gt_points)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        centre, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.25
        for ax in axes.ravel():
            ax.set_xlim(centre[0] - half, centre[0] + half)
            ax.set_ylim(centre[1] - half, centre[1] + half)
    fig.suptitle(fig_title, x=0.01, ha="left", fontsize=13, fontweight="bold", y=0.995)
    foot_in = (
        _footnote(fig, _r2_footnote(_n_variables(payloads[methods[0]]), "several test trials"))
        if r2_notes
        else 0.0
    )
    fig.tight_layout(rect=(0, foot_in / fig.get_size_inches()[1], 1, 0.97))
    return finish(fig)


def _plot_emg(
    methods, payloads, manifest, fig_title, units, trial=None, channels=None, r2_notes=True
):
    plt = pyplot()
    channels, names = _resolve_channels(manifest, channels)
    bin_size = float(manifest.get("bin_size") or 0.05)
    n_rows = len(channels)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(9.0, 1.9 * n_rows + 1.7),
        sharex="col",
        sharey="row",
        squeeze=False,
    )
    for col, tag in enumerate(("seen", "unseen")):
        first = payloads[methods[0]].get(tag) or {}
        actuals = _trials(first, "actual_trials")
        if not actuals:
            for r in range(n_rows):
                axes[r][col].text(
                    0.5, 0.5, "no trials", transform=axes[r][col].transAxes, ha="center"
                )
            continue
        sc_len = int(_scalar(first, "showcase_len", manifest.get("showcase_len") or 40))
        i_trial = int(_scalar(first, "showcase_trial_idx", manifest.get("example_trial_idx") or 0))
        start = int(_scalar(first, "showcase_start", manifest.get("example_start_bin") or 0))
        if trial == "median":
            preds_first = _trials(first, "pred_trials")
            i_trial = _median_error_trial(actuals, preds_first, max(start, 0), sc_len)
        elif trial is not None:
            i_trial = int(trial)
        i_trial = min(max(i_trial, 0), len(actuals) - 1)
        actual = actuals[i_trial]
        end = min(start + sc_len, actual.shape[0])
        start = min(start, max(end - 1, 0))
        t = np.arange(end - start) * bin_size
        for r, ch in enumerate(channels):
            ax = axes[r][col]
            if ch < actual.shape[1]:
                ax.plot(t, actual[start:end, ch], color=GROUND_TRUTH, lw=1.5, zorder=3)
            for name in methods:
                preds = _trials(payloads[name].get(tag) or {}, "pred_trials")
                if i_trial < len(preds) and ch < preds[i_trial].shape[1]:
                    ax.plot(
                        t,
                        preds[i_trial][start:end, ch],
                        color=color_for(name),
                        lw=1.5,
                        zorder=4,
                    )
            if col == 0:
                ax.set_ylabel(f"{names[r] if r < len(names) else ch}\n({units})")
            if r == 0:
                day_title = _day_title(manifest, tag)
                if trial is not None:
                    day_title += f" · test trial {i_trial + 1} of {len(actuals)}"
                ax.set_title(
                    day_title,
                    loc="center",
                    fontsize=12,
                    pad=6 + 13 * len(methods),
                )
                if r2_notes:
                    _r2_note(
                        ax,
                        [(m, _scalar(payloads[m].get(tag) or {}, "r2_overall")) for m in methods],
                        above=True,
                    )
            if r == n_rows - 1:
                ax.set_xlabel("Time (s)")
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=GROUND_TRUTH, lw=2.2, label="Ground truth")]
    handles += [Line2D([], [], color=color_for(m), lw=2.2, label=f"{m} (decoded)") for m in methods]
    foot_in = (
        _footnote(fig, _r2_footnote(_n_variables(payloads[methods[0]]), "one test trial"))
        if r2_notes
        else 0.0
    )
    height_in = fig.get_size_inches()[1]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, foot_in / height_in),
        frameon=False,
    )
    fig.suptitle(fig_title, x=0.01, ha="left", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, (foot_in + 0.32) / height_in, 1, 0.965))
    return finish(fig)


def plot_traces(
    results: Any,
    dataset_key: str | None = None,
    *,
    title: str | None = None,
    n_trials: int | None = None,
    units: str = "a.u.",
    trial: int | str | None = None,
    channels: Sequence[int | str] | None = None,
    r2_notes: bool = True,
):
    """Decoded behaviour versus ground truth on a seen day and an unseen day.

    Reach datasets (CO-M, RT-M) show 2-D x/y trajectories: a ground-truth row, then one
    row per method. EMG and force datasets (IW-J, PG-P) show the decoded channels over time
    on top of the ground truth. The left column is a seen day, the right an unseen day.
    The ground truth is near-black; ACORN is pink.

    Parameters
    ----------
    results : TrainResult, dict, or dict[str, TrainResult]
        One result (labelled "ACORN") or ``{method name: result}``. A bare plot
        payload (``result.plots[key]``) also works.
    dataset_key : str, optional
        Dataset whose payload to draw (``result.plots`` is keyed by dataset key).
    title : str, optional
        Defaults to the dataset's paper name.
    n_trials : int, optional
        Number of reach trials to overlay (default: dataset specific).
    units : str, optional
        Unit string for the axis labels.
    trial : int or ``"median"``, optional
        EMG datasets only: the test trial to draw on both days. ``"median"`` picks, for each
        day, the trial whose squared error (all channels, over the drawn window) is the median
        for the first method, so the trace is neither the best nor the worst one (trials
        shorter than half the median length are skipped); the other methods are drawn on the
        same trial. Default: the trial stored with the plot data.
    channels : sequence of int or str, optional
        EMG datasets only: muscles to draw, as label indices or names (``"FCR"``, ``"EMG_FCR"``).
        Default: the dataset's showcase muscle.
    r2_notes : bool, optional
        Write the per-panel ``<method> R² = x`` labels and the R² footnote (default ``True``).
        Pass ``False`` to leave them out, e.g. when the drawn unseen day is the last recording
        session and its score should not be called out; traces and title are unchanged.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        If the results carry no trace payload for the dataset (Perich and hippocampus
        runs do not export traces).
    """
    methods = c.named(results)
    payloads = {m: _payload(r, dataset_key) for m, r in methods.items()}
    first = payloads[next(iter(payloads))]
    manifest = dict(first.get("manifest") or {})
    key = str(manifest.get("dataset_key") or dataset_key or "")
    name = c.paper_name(key) if key else ""
    plot_type = str(manifest.get("plot_type") or "")
    fig_title = title or (
        f"{name}: decoded behaviour vs ground truth" if name else "Decoded behaviour"
    )
    with style_context():
        if plot_type == "emg":
            return _plot_emg(
                list(methods), payloads, manifest, fig_title, units, trial, channels, r2_notes
            )
        return _plot_reach(list(methods), payloads, manifest, fig_title, n_trials, units, r2_notes)
