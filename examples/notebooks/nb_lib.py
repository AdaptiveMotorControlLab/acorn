"""Helpers for the newcomer Jupyter demos in this folder.

Training still goes through ``TrainConfig`` / ``train_model``. This module only
handles optional save/load of a finished run, paper
display names, and matplotlib bar/trajectory plots.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

PAPER_NAMES = {
    "jango": "IW-J",
    "mihili_co": "CO-M",
    "mihili_rt": "RT-M",
    "pop": "PG-P",
}

DAY0_LABEL = "Day-0"
DAYK_LABEL = "Day-K"
NO_ADV_LABEL = "without adversarial training"
REACH_N_SHOW = 8


def paper_label(key: str) -> str:
    """Paper name for a registry key (IW-J, CO-M, RT-M, PG-P)."""
    return PAPER_NAMES.get(str(key), str(key))


def repo_root() -> Path:
    """Repo root: ``examples/notebooks/nb_lib.py`` is always two directories down."""
    return Path(__file__).resolve().parents[2]


def chdir_repo_root(start: str | Path | None = None) -> Path:
    """``os.chdir`` to the repo root (or ``start`` when tests pass one)."""
    root = Path(start).resolve() if start is not None else repo_root()
    os.chdir(root)
    return root


def prepare_demo() -> Path:
    """``chdir`` to the repo root and keep training logs at WARNING."""
    from acorn.log import ensure_console_logging, set_verbosity

    root = chdir_repo_root()
    set_verbosity("WARNING")
    ensure_console_logging()
    return root


def infer_and_rescore(
    result: Any, sessions: dict[str, Any], *, assume_yes: bool = True
) -> dict[str, Any]:
    """Run CTC inference on ``sessions``, then language-model rescore."""
    from acorn.eval.sequence import export_all_sessions

    device = next(result.model.parameters()).device
    payload = export_all_sessions(
        result.model,
        sessions,
        device,
        use_lm=True,
        assume_yes=assume_yes,
    )
    result.plots["export"] = payload
    return payload["lm"]


def rescore_sequence_result(result: Any, *, assume_yes: bool = True) -> dict[str, Any]:
    """Language-model rescore the CTC export already sitting on ``result.plots``."""
    from acorn.lm.runtime import rescore_session_exports
    from acorn.lm.schema import session_from_bundle

    export = (getattr(result, "plots", None) or {}).get("export") or {}
    sessions = export.get("sessions") or {}
    if not sessions:
        raise ValueError("TrainResult has no sequence export to rescore")
    return rescore_session_exports(
        [session_from_bundle(bundle) for bundle in sessions.values()],
        assume_yes=assume_yes,
    )


def try_load_run(resume_dir: str | Path | None) -> dict[str, Any] | None:
    """Load ``metrics.json`` and plot payloads written by ``examples.save_run``.

    Returns ``None`` when ``resume_dir`` is unset or has no metrics file, so the
    notebook can call ``train_model`` instead.
    """
    if not resume_dir:
        return None
    run_dir = Path(resume_dir)
    metrics_file = run_dir / "metrics.json"
    if not metrics_file.is_file():
        return None
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    plots: dict[str, Any] = {}
    for child in sorted(run_dir.iterdir()):
        plot_dir = child / "plot_data"
        if child.is_dir() and plot_dir.is_dir():
            plots[child.name] = _load_plot_payload(plot_dir)
    return {"metrics": metrics, "plots": plots}


def maybe_save_run(result: Any, save_dir: str | Path | None) -> None:
    """Write a ``TrainResult`` with ``examples.save_run.save_run`` when asked."""
    if result is None or not save_dir:
        return
    from examples.save_run import save_run

    save_run(result, save_dir)


def per_dataset_rows(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-session metric dicts from a ``TrainResult.metrics`` payload."""
    nested = metrics.get("per_dataset")
    if isinstance(nested, dict):
        return nested
    if "r2_holdout" in metrics:
        return {"_": metrics}
    return {}


def macaque_day_scores(metrics: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Paper name → Day-0 holdout R² and mean Day-K R²."""
    out: dict[str, dict[str, float]] = {}
    for key, row in per_dataset_rows(metrics).items():
        out[paper_label(key)] = {
            DAY0_LABEL: float(row["r2_holdout"]),
            DAYK_LABEL: float(row["r2_mean_other_days"]),
        }
    return out


def load_eval_xy(
    dataset_keys: list[str], *, assume_yes: bool = True
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Holdout neural bins and labels for the public noise/attack helpers."""
    import torch

    from acorn.data.registry import DATASET_REGISTRY

    x_by_key: dict[str, Any] = {}
    y_by_key: dict[str, Any] = {}
    for key in dataset_keys:
        spec = DATASET_REGISTRY[key]
        if spec.dataset_group == "perich":
            from acorn.data.groups.perich.load import load_perich_session

            arrays = load_perich_session(spec, assume_yes=assume_yes)
        elif spec.dataset_group == "hippo":
            from acorn.data.groups.hippo.load import load_hippo_session

            arrays = load_hippo_session(spec, assume_yes=assume_yes)
        else:
            raise ValueError(f"No holdout loader for dataset group {spec.dataset_group!r}")
        x_by_key[key] = torch.as_tensor(arrays["test_x"])
        y_by_key[key] = torch.as_tensor(arrays["test_y"])
    return x_by_key, y_by_key


def score_clean_noise_adv(
    result: Any,
    x_by_key: dict[str, Any],
    y_by_key: dict[str, Any],
    *,
    noise_std: float | None = None,
    attack_eps: float,
) -> dict[str, dict[str, float]]:
    """Clean holdout R² plus 10-step L2-attack R², and Gaussian-noise R² when asked."""
    from examples.eval_adv import score_result_adv
    from examples.eval_noise import score_result_noise

    clean = {key: float(row["r2_holdout"]) for key, row in per_dataset_rows(result.metrics).items()}
    out: dict[str, dict[str, float]] = {"clean": clean}
    if noise_std is not None:
        noise_raw = score_result_noise(result, x_by_key, y_by_key, [noise_std])
        out["noise"] = {key: float(values[noise_std]) for key, values in noise_raw.items()}
    adv_raw = score_result_adv(result, x_by_key, y_by_key, epsilon=attack_eps)
    out["adv"] = {key: float(value) for key, value in adv_raw.items()}
    return out


_MISSING_DEMO_EVAL_MSG = (
    "Noise and attack bars need this notebook's saved eval or a live "
    "TrainResult; this folder only has clean holdout R²."
)

_CONDITION_LABELS = {"clean": "clean", "noise": "Gaussian noise", "adv": "L2 attack"}
_CONDITION_ORDER = ("clean", "noise", "adv")


def holdout_as_eval(metrics: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Clean-only eval dict from ``r2_holdout`` (noise/attack omitted)."""
    clean: dict[str, float] = {}
    for key, row in per_dataset_rows(metrics).items():
        if "r2_holdout" in row:
            clean[str(key)] = float(row["r2_holdout"])
    return {"clean": clean}


def eval_scores_from_loaded(loaded: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Return ``demo_eval`` when this notebook saved it, else clean holdout.

    A generic ``examples.save_run`` folder has ``r2_holdout`` but no
    ``demo_eval``. Prints one line so a newcomer knows why noise/attack bars
    are missing.
    """
    metrics = loaded.get("metrics") if isinstance(loaded, dict) else None
    if not isinstance(metrics, dict):
        metrics = {}
    demo = metrics.get("demo_eval")
    if isinstance(demo, dict) and any(isinstance(row, dict) and row for row in demo.values()):
        return demo
    print(_MISSING_DEMO_EVAL_MSG)
    return holdout_as_eval(metrics)


def scores_for_key(eval_scores: dict[str, dict[str, float]], key: str) -> dict[str, float]:
    """One session's present conditions (omit missing noise/attack)."""
    out: dict[str, float] = {}
    for cond in _CONDITION_ORDER:
        by_key = eval_scores.get(cond)
        if isinstance(by_key, dict) and key in by_key and _finite(by_key[key]):
            out[cond] = float(by_key[key])
    return out


def mean_condition_scores(eval_scores: dict[str, dict[str, float]]) -> dict[str, float]:
    """Mean R² per present condition across sessions."""
    out: dict[str, float] = {}
    for cond in _CONDITION_ORDER:
        by_key = eval_scores.get(cond)
        if isinstance(by_key, dict) and by_key:
            values = [float(v) for v in by_key.values() if _finite(v)]
            if values:
                out[cond] = float(sum(values) / len(values))
    return out


def mean_eval_by_perich_task(
    eval_scores: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Average session scores into paper tasks (C-CO, C-RT, …)."""
    from collections import defaultdict

    from acorn.data.groups.perich import PERICH_DAYS, parse_perich_key

    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for cond, by_key in eval_scores.items():
        if not isinstance(by_key, dict):
            continue
        for key, value in by_key.items():
            if not _finite(value):
                continue
            task, _day = parse_perich_key(str(key))
            grouped[cond][task].append(float(value))
    tasks = [task for task in PERICH_DAYS if any(task in grouped[cond] for cond in grouped)]
    return {
        cond: {
            task: float(sum(grouped[cond][task]) / len(grouped[cond][task]))
            for task in tasks
            if task in grouped[cond]
        }
        for cond in _CONDITION_ORDER
        if cond in grouped
    }


def _pyplot():
    try:
        from matplotlib import pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Plotting these demos needs matplotlib in the same environment as Acorn."
        ) from exc
    plt.rcParams.update(
        {
            "savefig.transparent": True,
            "savefig.facecolor": "none",
            "figure.facecolor": (1.0, 1.0, 1.0, 0.0),
            "axes.facecolor": "none",
        }
    )
    return plt


def _show_figure(fig) -> None:
    """Embed ``fig`` as notebook image data, then close it.

    ``plt.show()`` does not store PNG for a ``list[Figure]`` cell result.
    IPython ``display(fig)`` writes ``image/png``; returning ``None`` avoids a
    Figure-repr ``execute_result``. When IPython is missing, ``plt.show()``
    still lets a PNG land on backends that capture it. Do not call both.
    Import as ``ipython_display`` so EMG channel names can keep the local
    name ``display``.
    """
    plt = _pyplot()
    try:
        from IPython.display import display as ipython_display
    except ImportError:
        ipython_display = None
    if ipython_display is not None:
        ipython_display(fig)
    else:
        plt.show()
    plt.close(fig)


def _show_html(html: str) -> None:
    try:
        from IPython.display import HTML
        from IPython.display import display as ipython_display
    except ImportError:
        print(html)
        return
    ipython_display(HTML(html))


_INK = "#3A3A3A"
_MUTED = "#6A6A6A"
_GRID = "#C8C8C8"
_HALO = "#F7F7F5"
_CORAL = "#E85D4C"
_BLUE = "#3D7AEE"
_VIOLET = "#7C6CF0"
_TEAL = "#2A9D8F"
_ORANGE = _CORAL
_PURPLE = _VIOLET
_FG = _INK
_PALETTE = (_CORAL, _BLUE, _VIOLET, _TEAL)
_MARK_ALPHA = 0.82
_HATCH_EDGE = "#1A1A1A"
_GROUP_SPAN = 0.74
_INTRA_GAP = 0.034
_MAX_BAR_WIDTH = 0.20


def _halo():
    from matplotlib import patheffects

    return [patheffects.withStroke(linewidth=2.6, foreground=_HALO)]


def _ink_text(artist):
    if artist is None:
        return
    artist.set_color(_INK)
    artist.set_path_effects(_halo())


def _theme_axes(ax, *, grid=True):
    ax.set_facecolor("none")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_MUTED)
    ax.spines["bottom"].set_color(_MUTED)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(length=3.2, width=0.6, colors=_INK)
    _ink_text(ax.xaxis.label)
    _ink_text(ax.yaxis.label)
    _ink_text(ax.title)
    ax.title.set_ha("left")
    if grid:
        ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _theme_figure(fig, axes):
    fig.patch.set_facecolor((1.0, 1.0, 1.0, 0.0))
    fig.patch.set_alpha(0.0)
    for ax in np.atleast_1d(axes).ravel():
        _theme_axes(ax)


def _ink_figure(fig):
    for ax in fig.axes:
        _ink_text(ax.title)
        _ink_text(ax.xaxis.label)
        _ink_text(ax.yaxis.label)
        for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
            _ink_text(label)
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                _ink_text(text)
    if fig._suptitle is not None:
        _ink_text(fig._suptitle)


def _set_title(ax, text, *, pad=34):
    ax.set_title(text, pad=pad, color=_INK)
    ax.title.set_ha("left")
    ax.title.set_x(0.0)
    _ink_text(ax.title)


def _legend_label(name: str) -> str:
    return name.replace("without adversarial training", "no-adv").replace(
        "Without adversarial training", "no-adv"
    )


def _outside_legend(ax, *, ncol: int | None = None, fontsize=None):
    from matplotlib.patches import Patch

    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None
    labels = [_legend_label(label) for label in labels]
    if ncol is None:
        ncol = min(len(labels), 6)
    swatches = []
    for i, label in enumerate(labels):
        color = _color_for_name(label, i)
        hatch = _hatch_for_name(label)
        swatches.append(
            Patch(
                facecolor=color,
                edgecolor=_HATCH_EDGE if hatch else color,
                hatch=hatch,
                linewidth=0.7,
                alpha=_MARK_ALPHA,
            )
        )
    kwargs: dict[str, Any] = {
        "frameon": False,
        "loc": "lower left",
        "bbox_to_anchor": (0.0, 1.02),
        "ncol": ncol,
        "borderaxespad": 0.0,
        "handlelength": 1.15,
        "handleheight": 0.85,
        "columnspacing": 1.25,
        "handletextpad": 0.4,
        "labelcolor": _INK,
    }
    if fontsize is not None:
        kwargs["fontsize"] = fontsize
    elif max(len(label) for label in labels) >= 18:
        kwargs["fontsize"] = 8.5
    plt = _pyplot()
    with plt.rc_context({"hatch.color": _HATCH_EDGE, "hatch.linewidth": 1.25}):
        legend = ax.legend(swatches, labels, **kwargs)
    if legend is not None:
        for text in legend.get_texts():
            _ink_text(text)
    return legend


def _is_no_adv(name: str) -> bool:
    key = name.lower()
    return "without" in key or "no-adv" in key or "no adv" in key


def _color_for_name(name: str, index: int) -> str:
    key = name.lower()
    if "predicted" in key or key.endswith(" pred"):
        return _BLUE
    if "actual" in key:
        return _CORAL
    if "clean" in key:
        return _CORAL
    if "noise" in key:
        return _BLUE
    if "attack" in key or key.endswith("l2") or "l2 " in key:
        return _VIOLET
    if "day-0" in key:
        return _CORAL
    if "day-k" in key:
        return _BLUE
    if "cebra" in key:
        return _BLUE
    if _is_no_adv(name):
        return _BLUE
    if "acorn" in key:
        return _CORAL
    return _PALETTE[index % len(_PALETTE)]


def _hatch_for_name(name: str) -> str | None:
    return "///" if _is_no_adv(name) else None


def _bar_offsets(n_series: int) -> tuple[np.ndarray, float]:
    n = max(int(n_series), 1)
    width = min(_MAX_BAR_WIDTH, (_GROUP_SPAN - (n - 1) * _INTRA_GAP) / n)
    span = n * width + (n - 1) * _INTRA_GAP
    start = -span / 2.0 + width / 2.0
    offsets = start + np.arange(n, dtype=float) * (width + _INTRA_GAP)
    return offsets, width


def _plot_line(ax, xs, ys, *, label=None, color=None, **kwargs):
    kw: dict[str, Any] = {
        "solid_capstyle": "butt",
        "solid_joinstyle": "miter",
        "lw": 2.0,
        "alpha": _MARK_ALPHA,
    }
    if color is not None:
        kw["color"] = color
    kw.update(kwargs)
    return ax.plot(xs, ys, label=label, **kw)


def _finite(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number


def _bar_height(value: float, *, bar_bottom: float, clamp_min: float | None) -> float:
    """Return matplotlib bar height so the patch runs from ``bar_bottom`` to value."""
    if value != value:
        return value
    if clamp_min is not None:
        value = max(value, clamp_min)
    return value - bar_bottom


def _loss_clamp_bounds(
    series: list[list[float]], *, warmup: float = 0.05
) -> tuple[float, float] | None:
    """Y-limits from the post-warmup tail so the first-step spike does not dominate."""
    vals: list[float] = []
    for raw in series:
        if not raw:
            continue
        start = min(max(int(len(raw) * warmup), 1), max(len(raw) - 1, 0))
        vals.extend(raw[start:])
    if not vals:
        return None
    lo = float(min(vals))
    hi = float(max(vals))
    pad = 0.08 * (hi - lo) if hi > lo else max(abs(hi) * 0.08, 0.05)
    return max(0.0, lo - pad), hi + pad


def plot_sequence_train_losses(
    histories: dict[str, list[dict[str, Any]]],
    *,
    title: str = "Training loss",
    session_key: str | None = None,
    window: int = 51,
):
    """Smoothed CTC and InfoNCE curves from ``TrainResult.history`` (after training)."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.8), sharex=True)
    drawn: list[tuple[object, str, list[int], list[float]]] = []
    ctc_series: list[list[float]] = []
    nce_series: list[list[float]] = []
    for name, rows in histories.items():
        steps: list[int] = []
        ctc: list[float] = []
        infonce: list[float] = []
        for row in rows or []:
            if row.get("phase") != "ctc_step":
                continue
            ctc_map = row.get("ctc") or {}
            nce_map = row.get("infonce") or {}
            if session_key is not None:
                if session_key not in ctc_map or session_key not in nce_map:
                    continue
                ctc_val = ctc_map[session_key]
                nce_val = nce_map[session_key]
            else:
                if not ctc_map or not nce_map:
                    continue
                ctc_val = sum(float(v) for v in ctc_map.values()) / len(ctc_map)
                nce_val = sum(float(v) for v in nce_map.values()) / len(nce_map)
            steps.append(int(row["step"]))
            ctc.append(float(ctc_val))
            infonce.append(float(nce_val))
        ctc_s = _smooth_sentence_errors(ctc, window=window)
        nce_s = _smooth_sentence_errors(infonce, window=window)
        ctc_series.append(ctc_s)
        nce_series.append(nce_s)
        drawn.append((axes[0], name, steps, ctc_s))
        drawn.append((axes[1], name, steps, nce_s))
    bounds = {axes[0]: _loss_clamp_bounds(ctc_series), axes[1]: _loss_clamp_bounds(nce_series)}
    for ax, name, steps, ys in drawn:
        lo_hi = bounds.get(ax)
        if lo_hi is not None:
            lo, hi = lo_hi
            ys = np.clip(np.asarray(ys, dtype=float), lo, hi).tolist()
        _plot_line(
            ax,
            steps,
            ys,
            label=name,
            color=_color_for_name(name, 0),
            linestyle="--" if _is_no_adv(name) else "-",
        )
    all_steps = [step for _ax, _name, steps, _ys in drawn for step in steps]
    for ax in (axes[0], axes[1]):
        lo_hi = bounds.get(ax)
        if lo_hi is not None:
            ax.set_ylim(*lo_hi)
        if all_steps:
            lo_x, hi_x = float(min(all_steps)), float(max(all_steps))
            ax.set_xlim(lo_x, hi_x)
            if hi_x <= 3000.5:
                ax.set_xticks([0, 1000, 2000, 3000])
        ax.set_xlabel("step")
        _outside_legend(ax)
    _set_title(axes[0], "CTC")
    _set_title(axes[1], "InfoNCE")
    axes[0].set_ylabel("loss")
    fig.suptitle(title, color=_INK, x=0.01, ha="left")
    _theme_figure(fig, axes)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    _ink_figure(fig)
    _show_figure(fig)


def plot_grouped_bars(
    groups: dict[str, dict[str, float]],
    *,
    title: str,
    ylabel: str = "R²",
    group_order: list[str] | None = None,
    series_order: list[str] | None = None,
    bar_bottom: float = 0.0,
    clamp_min: float | None = None,
):
    """Grouped matplotlib bars. ``groups`` maps an x-tick to series → height."""
    plt = _pyplot()

    ticks = group_order or list(groups)
    series = series_order or _union_series(groups)
    series = [name for name in series if any(name in (groups.get(tick) or {}) for tick in ticks)]
    n_groups = max(len(ticks), 1)
    n_series = max(len(series), 1)
    x = np.arange(n_groups, dtype=float)
    offsets, width = _bar_offsets(n_series)
    fig, ax = plt.subplots(figsize=(max(6.4, 1.55 * n_groups + 2.5), 4.55))
    with plt.rc_context({"hatch.color": _HATCH_EDGE, "hatch.linewidth": 1.25}):
        for i, name in enumerate(series):
            heights = [
                _bar_height(
                    float(groups.get(tick, {}).get(name, float("nan"))),
                    bar_bottom=bar_bottom,
                    clamp_min=clamp_min,
                )
                for tick in ticks
            ]
            color = _color_for_name(name, i)
            hatch = _hatch_for_name(name)
            ax.bar(
                x + offsets[i],
                heights,
                width,
                bottom=bar_bottom,
                label=name,
                color=color,
                edgecolor=_HATCH_EDGE if hatch else color,
                linewidth=0.35 if hatch else 0.0,
                hatch=hatch,
                alpha=_MARK_ALPHA,
                zorder=2,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(
        ticks, rotation=30 if n_groups > 4 else 0, ha="right" if n_groups > 4 else "center"
    )
    pad = 0.58
    ax.set_xlim(-pad, n_groups - 1 + pad)
    ax.set_ylabel(ylabel)
    _set_title(ax, title)
    ax.axhline(0.0, color=_MUTED, linewidth=0.7, zorder=3)
    if bar_bottom != 0.0:
        _ymin, ymax = ax.get_ylim()
        ax.set_ylim(bar_bottom, ymax)
    _theme_figure(fig, ax)
    _outside_legend(ax)
    fig.tight_layout()
    _ink_figure(fig)
    _show_figure(fig)


def _smooth_sentence_errors(values: list[float], *, window: int = 21) -> list[float]:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return []
    k = min(max(int(window), 1), int(x.size))
    if k < 2:
        return x.tolist()
    kernel = np.ones(k, dtype=float) / k
    pad = k // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: x.size].tolist()


def plot_error_over_sentences(
    series: dict[str, dict[str, list[float]]],
    *,
    metrics: tuple[str, ...] = ("WER", "CER"),
    xlabel: str = "number of sentences",
):
    """Side-by-side error curves vs sentence index."""
    plt = _pyplot()
    names = list(series)
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(max(6.0, 7.0 * len(metrics)), 5), squeeze=False
    )
    for ax, metric in zip(axes[0], metrics, strict=True):
        key = metric.lower()
        for i, name in enumerate(names):
            values = [float(v) for v in (series.get(name) or {}).get(key) or ()]
            if values:
                _plot_line(
                    ax,
                    range(len(values)),
                    values,
                    label=name,
                    color=_color_for_name(name, i),
                    linestyle="--" if _is_no_adv(name) else "-",
                )
        _set_title(ax, metric)
        ax.set_ylabel(metric)
        ax.set_xlabel(xlabel)
        _outside_legend(ax)
    _theme_figure(fig, axes)
    fig.tight_layout()
    _ink_figure(fig)
    _show_figure(fig)


def plot_nlp21_rescore_reports(reports: dict[str, dict[str, Any]]):
    """Draw WER/CER curves from one or more live LM reports."""
    series: dict[str, dict[str, list[float]]] = {}
    for name, report in reports.items():
        wer_list = report.get("lm_wer_by_sentence") or [float(report["lm_wer"])]
        cer_list = report.get("lm_cer_by_sentence") or [float(report["lm_char_cer"])]
        series[name] = {
            "wer": _smooth_sentence_errors([float(v) for v in wer_list]),
            "cer": _smooth_sentence_errors([float(v) for v in cer_list]),
        }
    plot_error_over_sentences(series)
    for name, report in reports.items():
        print(f"{name} WER/CER:", report.get("lm_wer"), report.get("lm_char_cer"))


def plot_nlp21_rescore_report(report: dict[str, Any], *, label: str = "this run"):
    """Draw WER/CER curves from a live ``rescore_sequence_result`` dict."""
    plot_nlp21_rescore_reports({label: report})


_PRED_WRAP = 21
_PRED_MISMATCH = "#d62728"
_NLP21_N_SEEN_FALLBACK = 109


def _export_bundle(result: Any, session_key: str = "nlp21") -> dict[str, Any]:
    export = (getattr(result, "plots", None) or {}).get("export") or {}
    sessions = export.get("sessions") or {}
    bundle = sessions.get(session_key)
    if not bundle:
        raise ValueError(f"TrainResult has no {session_key} export")
    return bundle


def _ids_to_text(ids: list[int], vocab: list[str]) -> str:
    parts: list[str] = []
    for idx in ids:
        if 0 <= idx < len(vocab) and vocab[idx] != "<BLANK>":
            parts.append(vocab[idx])
    return "".join(parts)


def _pretty_nlp(text: str) -> str:
    from acorn.lm.normalize import normalize_nlp

    return normalize_nlp(text).lower()


def _nlp21_n_seen() -> int:
    from acorn.data.sequence.loaders.nlp21 import (
        _SEED,
        _find_dir,
        _nlp21_sentences_with_borders,
    )
    from acorn.utils.constants import DATA_DIR

    try:
        seed, _ = _nlp21_sentences_with_borders(
            _find_dir(DATA_DIR / "nlp21", _SEED), train=False, valid=True
        )
    except (OSError, ValueError, FileNotFoundError):
        return _NLP21_N_SEEN_FALLBACK
    return len(seed) if seed else _NLP21_N_SEEN_FALLBACK


def greedy_sentence_report(result: Any, *, session_key: str = "nlp21") -> dict[str, Any]:
    """Greedy CTC per-sentence WER/CER from a sequence ``TrainResult`` export."""
    import torch

    from acorn.eval.sequence import greedy_decode
    from acorn.lm.scoring import score_lm_metrics, sentence_error_rates

    bundle = _export_bundle(result, session_key)
    vocab = [str(tok) for tok in bundle["vocab"]]
    blank = int(bundle["blank_index"])
    transcripts = [str(text) for text in bundle["transcripts"] or ()]
    hyps: list[str] = []
    for logit in bundle["logits"]:
        tensor = torch.as_tensor(logit).unsqueeze(0)
        length = torch.tensor([tensor.shape[1]], dtype=torch.long)
        decoded = greedy_decode(tensor, length, blank=blank)[0]
        hyps.append(_ids_to_text(decoded, vocab))
    if len(hyps) != len(transcripts):
        raise ValueError(f"{session_key}: n_hyp={len(hyps)} != n_transcripts={len(transcripts)}")
    task_key = str(bundle.get("task_key") or "nlp")
    wer_list, cer_list = sentence_error_rates(hyps, transcripts, task_key)
    wer, cer = score_lm_metrics(hyps, transcripts, task_key)
    return {
        "decoded": hyps,
        "transcripts": transcripts,
        "wer_by_sentence": wer_list,
        "cer_by_sentence": cer_list,
        "wer": wer,
        "cer": cer,
        "task_key": task_key,
    }


def plot_nlp21_greedy_reports(reports: dict[str, dict[str, Any]]):
    """Draw greedy CER vs sentence index (WER lives in the LM notebook)."""
    series: dict[str, dict[str, list[float]]] = {}
    for name, report in reports.items():
        cer_list = report.get("cer_by_sentence") or [float(report["cer"])]
        series[name] = {
            "cer": _smooth_sentence_errors([float(v) for v in cer_list]),
        }
    plot_error_over_sentences(series, metrics=("CER",))
    for name, report in reports.items():
        print(f"{name} CER:", report.get("cer"))


def _edit_align(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, str]]:
    """Insert/delete alignment: match, extra hyp token, or missed ref token."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1)
    out: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            out.append((hyp[j - 1], "match"))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or dp[i][j] == dp[i - 1][j] + 1):
            out.append((ref[i - 1], "delete"))
            i -= 1
        else:
            out.append((hyp[j - 1], "insert"))
            j -= 1
    out.reverse()
    return out


def _align_hyp_tokens(ref: str, hyp: str) -> list[tuple[str, str]]:
    """LCS tokens: match, extra hyp char, or missed ref char."""
    return _edit_align(list(ref), list(hyp))


def prediction_html(ref: str, hyp: str, *, width: int = _PRED_WRAP) -> str:
    """Uppercase greedy prediction; spaces as ``-`` so mismatches can go red."""
    tokens = _align_hyp_tokens(_pretty_nlp(ref), _pretty_nlp(hyp))
    if not tokens:
        return ""
    shown_cells = []
    for ch, kind in tokens:
        if ch == " ":
            shown = "-"
        elif kind == "delete":
            shown = "*"
        else:
            shown = ch.upper()
        if kind == "match":
            shown_cells.append(shown)
        else:
            shown_cells.append(f'<span style="color:{_PRED_MISMATCH}">{shown}</span>')
    lines: list[str] = []
    i = 0
    while i < len(shown_cells):
        take = width
        if i + width < len(shown_cells) and len(shown_cells) - (i + width) == 1:
            take = width + 1
        lines.append("|".join(shown_cells[i : i + take]))
        i += take
    return "<br>".join(lines)


def lm_prediction_html(ref: str, hyp: str) -> str:
    """Uppercase word-level prediction; substitutions and extras in red."""
    from acorn.lm.normalize import words

    ref_words = [w.lower() for w in words(ref, "nlp")]
    hyp_words = [w.lower() for w in words(hyp, "nlp")]
    parts: list[str] = []
    for word, kind in _edit_align(ref_words, hyp_words):
        if kind == "delete":
            continue
        shown = _escape(word.upper())
        if kind == "match":
            parts.append(shown)
        else:
            parts.append(f'<span style="color:{_PRED_MISMATCH}">{shown}</span>')
    return " ".join(parts)


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def _examples_table_html(
    title: str,
    rows: list[dict[str, Any]],
    *,
    metric: str = "CER",
    score_key: str = "cer",
) -> str:
    score = 'style="text-align:left;vertical-align:top;width:4.5em"'
    gt = 'style="text-align:left;vertical-align:top;width:42%"'
    pred = (
        'style="text-align:left;vertical-align:top;width:52%;'
        'font-family:monospace;line-height:1.45"'
    )
    parts = [
        f"<h3>{_escape(title)}</h3>",
        '<table style="text-align:left;vertical-align:top;width:100%;table-layout:fixed">',
        "<thead>"
        f"<tr><th {score}>{_escape(metric)}</th><th {gt}>Ground Truth</th>"
        f"<th {pred}>Prediction</th></tr></thead>",
        "<tbody>",
    ]
    for row in rows:
        parts.append(
            "<tr>"
            f"<td {score}>{float(row[score_key]):.3f}</td>"
            f"<td {gt}>{_escape(str(row['gt']))}</td>"
            f"<td {pred}>{row['pred_html']}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")
    return "".join(parts)


def show_nlp21_example_tables(
    result: Any,
    *,
    n: int = 20,
    n_seen: int | None = None,
    session_key: str = "nlp21",
):
    """Lowest-CER greedy sentences on the seen holdout, then the unseen days."""
    report = greedy_sentence_report(result, session_key=session_key)
    cers = [float(v) for v in report["cer_by_sentence"]]
    refs = report["transcripts"]
    hyps = report["decoded"]
    split = n_seen if n_seen is not None else min(_nlp21_n_seen(), len(cers))
    split = max(0, min(int(split), len(cers)))

    def rows_for(indices: list[int]) -> list[dict[str, Any]]:
        picked = sorted(indices, key=lambda i: (cers[i], i))[:n]
        out: list[dict[str, Any]] = []
        for i in picked:
            out.append(
                {
                    "cer": cers[i],
                    "gt": _pretty_nlp(refs[i]),
                    "pred_html": prediction_html(refs[i], hyps[i]),
                }
            )
        return out

    html = _examples_table_html("Seen", rows_for(list(range(split)))) + _examples_table_html(
        "Unseen", rows_for(list(range(split, len(cers))))
    )
    _show_html(html)


def show_nlp21_lm_example_tables(
    report: dict[str, Any],
    *,
    n: int = 20,
    n_seen: int | None = None,
):
    """First ``n`` LM sentences on the seen holdout, then the unseen days, by WER."""
    wers = [float(v) for v in report["lm_wer_by_sentence"]]
    refs = [str(t) for t in report["transcripts"]]
    hyps = [str(t) for t in report["decoded"]]
    if not (len(wers) == len(refs) == len(hyps)):
        raise ValueError(
            f"LM report length mismatch: n_wer={len(wers)} n_ref={len(refs)} n_hyp={len(hyps)}"
        )
    split = n_seen if n_seen is not None else min(_nlp21_n_seen(), len(wers))
    split = max(0, min(int(split), len(wers)))

    def rows_for(indices: list[int]) -> list[dict[str, Any]]:
        picked = sorted(indices[:n], key=lambda i: (wers[i], i))
        out: list[dict[str, Any]] = []
        for i in picked:
            out.append(
                {
                    "wer": wers[i],
                    "gt": _pretty_nlp(refs[i]),
                    "pred_html": lm_prediction_html(refs[i], hyps[i]),
                }
            )
        return out

    html = _examples_table_html(
        "Seen", rows_for(list(range(split))), metric="WER", score_key="wer"
    ) + _examples_table_html(
        "Unseen", rows_for(list(range(split, len(wers)))), metric="WER", score_key="wer"
    )
    _show_html(html)


def plot_condition_bars(
    methods: dict[str, dict[str, float]],
    *,
    title: str,
    conditions: tuple[str, ...] = _CONDITION_ORDER,
    bar_bottom: float = 0.0,
    clamp_min: float | None = None,
):
    """One group per method; skip missing noise/attack (plot clean only)."""
    present = [
        cond
        for cond in conditions
        if any(cond in scores and _finite(scores.get(cond)) for scores in methods.values())
    ]
    groups = {
        method: {
            _CONDITION_LABELS[cond]: float(scores[cond])
            for cond in present
            if cond in scores and _finite(scores[cond])
        }
        for method, scores in methods.items()
    }
    return plot_grouped_bars(
        groups,
        title=title,
        series_order=[_CONDITION_LABELS[cond] for cond in present],
        bar_bottom=bar_bottom,
        clamp_min=clamp_min,
    )


def plot_session_condition_bars(
    eval_scores: dict[str, dict[str, float]],
    *,
    title: str,
    label_fn=None,
):
    """One group per session; skip missing noise/attack (plot clean only)."""
    rename = label_fn or (lambda key: str(key))
    present = [cond for cond in _CONDITION_ORDER if isinstance(eval_scores.get(cond), dict)]
    keys: list[str] = []
    for cond in present:
        for key in eval_scores[cond]:
            if key not in keys:
                keys.append(key)
    groups: dict[str, dict[str, float]] = {}
    for key in keys:
        row: dict[str, float] = {}
        for cond in present:
            by_key = eval_scores.get(cond) or {}
            if key in by_key and _finite(by_key[key]):
                row[_CONDITION_LABELS[cond]] = float(by_key[key])
        if row:
            groups[rename(key)] = row
    return plot_grouped_bars(
        groups,
        title=title,
        series_order=[_CONDITION_LABELS[cond] for cond in present],
    )


def plot_macaque_day_bars(metrics: dict[str, Any], *, title: str):
    """Day-0 holdout vs mean Day-K R² for each paper dataset."""
    scores = macaque_day_scores(metrics)
    return plot_grouped_bars(
        scores,
        title=title,
        series_order=[DAY0_LABEL, DAYK_LABEL],
    )


def plot_acorn_vs_no_adv(
    metrics_acorn: dict[str, Any],
    metrics_other: dict[str, Any] | None,
    *,
    title: str,
):
    """Grouped ACORN vs without-adversarial bars for Day-0 and Day-K.

    When ``metrics_other`` is missing, this run is plotted alone.
    """
    acorn = macaque_day_scores(metrics_acorn)
    other = macaque_day_scores(metrics_other) if metrics_other else {}
    groups: dict[str, dict[str, float]] = {}
    for name in acorn:
        row = {
            f"ACORN {DAY0_LABEL}": acorn[name][DAY0_LABEL],
            f"ACORN {DAYK_LABEL}": acorn[name][DAYK_LABEL],
        }
        if name in other:
            row[f"{NO_ADV_LABEL} {DAY0_LABEL}"] = other[name][DAY0_LABEL]
            row[f"{NO_ADV_LABEL} {DAYK_LABEL}"] = other[name][DAYK_LABEL]
        groups[name] = row
    order = [
        f"ACORN {DAY0_LABEL}",
        f"{NO_ADV_LABEL} {DAY0_LABEL}",
        f"ACORN {DAYK_LABEL}",
        f"{NO_ADV_LABEL} {DAYK_LABEL}",
    ]
    return plot_grouped_bars(groups, title=title, series_order=order)


def plot_behavior_traces(plots: dict[str, Any] | None, *, title_prefix: str = ""):
    """Day-0 / Day-K EMG or reach traces from ``TrainResult.plots``."""
    plt = _pyplot()

    if not plots:
        print("No behavior traces on this run (nothing to plot).")
        return None
    n = 0
    for key, payload in plots.items():
        if key == "export" or not isinstance(payload, dict):
            continue
        if "day0" not in payload and "manifest" not in payload:
            continue
        _plot_one_behavior(payload, paper_label(key), title_prefix, plt)
        n += 1
    if not n:
        print("No behavior traces on this run (nothing to plot).")
    return None


def _union_series(groups: dict[str, dict[str, float]]) -> list[str]:
    seen: list[str] = []
    for row in groups.values():
        for name in row:
            if name not in seen:
                seen.append(name)
    return seen


def _load_plot_payload(plot_dir: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    manifest_path = plot_dir / "manifest.json"
    if manifest_path.is_file():
        payload["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    for tag in ("day0", "dayk"):
        npz_path = plot_dir / f"{tag}.npz"
        if npz_path.is_file():
            payload[tag] = _npz_mapping(npz_path)
    return payload


def _npz_mapping(path: Path) -> dict[str, Any]:
    loaded = np.load(path, allow_pickle=True)
    return {name: loaded[name] for name in loaded.files}


def _trial_list(day: dict[str, Any], field: str) -> list[Any]:
    raw = day.get(field)
    if raw is None:
        return []
    if isinstance(raw, np.ndarray) and raw.dtype == object:
        return [raw[i] for i in range(raw.shape[0])]
    if isinstance(raw, np.ndarray) and raw.ndim >= 2:
        return [raw[i] for i in range(raw.shape[0])]
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return []


def _plot_one_behavior(payload: dict[str, Any], name: str, title_prefix: str, plt):
    manifest = payload.get("manifest") or {}
    plot_type = str(manifest.get("plot_type") or "")
    heading = f"{title_prefix}{name}".strip()
    if plot_type == "emg":
        return _plot_emg_days(payload, manifest, heading, plt)
    return _plot_reach_days(payload, manifest, heading, plt)


def _fit_shared_emg_ylim(axes, *, extra_low: float = 0.18) -> None:
    ys: list[np.ndarray] = []
    for ax in np.atleast_1d(axes).ravel():
        for line in ax.lines:
            data = np.asarray(line.get_ydata(), dtype=float)
            data = data[np.isfinite(data)]
            if data.size:
                ys.append(data)
    if not ys:
        return
    vals = np.concatenate(ys)
    lo, hi = float(vals.min()), float(vals.max())
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    lo_pad = max(extra_low * span, 0.10)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_ylim(lo - lo_pad, hi + 0.04 * span)


def _plot_emg_days(payload: dict[str, Any], manifest: dict[str, Any], heading: str, plt):
    channels = list(manifest.get("plot_channel_indices") or [0])
    display = list(manifest.get("plot_channel_display") or [str(i) for i in channels])
    showcase_len = int(manifest.get("showcase_len") or 40)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
    for ax, tag, subtitle in (
        (axes[0], "day0", DAY0_LABEL),
        (axes[1], "dayk", DAYK_LABEL),
    ):
        day = payload.get(tag) or {}
        actuals = _trial_list(day, "actual_trials")
        preds = _trial_list(day, "pred_trials")
        if not actuals:
            ax.set_title(f"{heading} — {subtitle} (no trials)")
            continue
        trial_idx = int(day.get("showcase_trial_idx", manifest.get("example_trial_idx") or 0))
        start = int(day.get("showcase_start", manifest.get("example_start_bin") or 0))
        trial_idx = min(max(trial_idx, 0), len(actuals) - 1)
        actual = np.asarray(actuals[trial_idx])
        pred = np.asarray(preds[trial_idx]) if trial_idx < len(preds) else None
        end = min(start + showcase_len, actual.shape[0])
        start = min(start, max(end - 1, 0))
        t = np.arange(end - start) * float(manifest.get("bin_size") or 0.05)
        for i, ch in enumerate(channels):
            if ch >= actual.shape[1]:
                continue
            label = display[i] if i < len(display) else str(ch)
            _plot_line(
                ax,
                t,
                actual[start:end, ch],
                label=f"{label} actual",
                color=_CORAL,
                lw=1.3,
            )
            if pred is not None and ch < pred.shape[1]:
                _plot_line(
                    ax,
                    t,
                    pred[start:end, ch],
                    label=f"{label} predicted",
                    color=_BLUE,
                    lw=1.1,
                    linestyle="--",
                )
        ax.set_ylabel("EMG")
        bin_size = float(manifest.get("bin_size") or 0.05)
        sec = int(manifest.get("showcase_len") or 40) * bin_size
        _set_title(ax, f"{heading} — {subtitle} ({sec:g} s showcase)", pad=28)
        _outside_legend(ax, ncol=2, fontsize=8)
    if "IW-J" in heading:
        _fit_shared_emg_ylim(axes)
    axes[-1].set_xlabel("time (s)")
    _theme_figure(fig, axes)
    fig.tight_layout()
    _ink_figure(fig)
    _show_figure(fig)


def _reach_match_error(actual: Any, pred: Any, dims: list[int]) -> float:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    if a.ndim != 2 or p.ndim != 2 or a.shape[1] <= max(dims) or p.shape[1] <= max(dims):
        return float("inf")
    n = min(a.shape[0], p.shape[0])
    if n < 2:
        return float("inf")
    diff = a[:n, dims] - p[:n, dims]
    return float(np.mean(diff * diff))


def _closest_rtm_index(
    actuals: list[Any], preds: list[Any], indices: list[int], dims: list[int]
) -> list[int]:
    best_i: int | None = None
    best_err = float("inf")
    for i in indices:
        if i >= len(preds):
            continue
        err = _reach_match_error(actuals[i], preds[i], dims)
        if err < best_err:
            best_err = err
            best_i = i
    if best_i is None:
        return indices[:1]
    return [best_i]


def _rtm_plot_indices(
    day: dict[str, Any], actuals: list[Any], preds: list[Any], tag: str, dims: list[int]
):
    from acorn.eval.plot_config import RTM_TRIAL_INDICES

    raw = day.get("plot_trial_indices")
    if raw is None:
        raw = RTM_TRIAL_INDICES.get(tag, ())
    raw_idx = [int(v) for v in np.asarray(raw).reshape(-1).tolist()]
    indices = [i for i in raw_idx if 0 <= i < len(actuals)]
    return _closest_rtm_index(actuals, preds, indices, dims)


def _plot_reach_days(payload: dict[str, Any], manifest: dict[str, Any], heading: str, plt):
    from acorn.eval.plot_config import COM_N_SHOW

    dims = list(manifest.get("pos_dims") or [0, 1])
    dataset_key = str(manifest.get("dataset_key") or "")
    is_com = dataset_key == "mihili_co"
    is_rtm = dataset_key == "mihili_rt"
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True, sharey=True)
    for ax, tag, subtitle in (
        (axes[0], "day0", DAY0_LABEL),
        (axes[1], "dayk", DAYK_LABEL),
    ):
        day = payload.get(tag) or {}
        if is_rtm:
            actuals = _trial_list(day, "actual_trials") or _trial_list(day, "all_actual_trials")
            preds = _trial_list(day, "pred_trials") or _trial_list(day, "all_pred_trials")
            show_idx = _rtm_plot_indices(day, actuals, preds, tag, dims)
        else:
            actuals = _trial_list(day, "all_actual_trials") or _trial_list(day, "actual_trials")
            preds = _trial_list(day, "all_pred_trials") or _trial_list(day, "pred_trials")
            cap = COM_N_SHOW if is_com else REACH_N_SHOW
            show_idx = list(range(min(cap, len(actuals))))
        for i in show_idx:
            actual = np.asarray(actuals[i])
            if actual.ndim != 2 or actual.shape[1] <= max(dims):
                continue
            if is_com:
                actual_color, pred_color = _CORAL, _CORAL
            else:
                actual_color, pred_color = _CORAL, _BLUE
            _plot_line(
                ax,
                actual[:, dims[0]],
                actual[:, dims[1]],
                color=actual_color,
                alpha=0.4,
                lw=0.8,
            )
            if i < len(preds):
                pred = np.asarray(preds[i])
                if pred.ndim == 2 and pred.shape[1] > max(dims):
                    _plot_line(
                        ax,
                        pred[:, dims[0]],
                        pred[:, dims[1]],
                        color=pred_color,
                        alpha=0.65,
                        lw=0.8,
                    )
        _set_title(ax, f"{heading} — {subtitle}", pad=16)
        ax.set_xlabel("x")
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("y")
    _theme_figure(fig, axes)
    for ax in axes:
        _theme_axes(ax, grid=False)
    fig.tight_layout()
    _ink_figure(fig)
    _show_figure(fig)
