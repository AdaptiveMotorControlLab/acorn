"""Export trial predictions for offline plotting (see plot/)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from acorn.data.splits import TRAIN_FRAC, load_day_trials
from acorn.eval.plot_config import (
    BIN_SIZE,
    PLOT_DEFAULTS,
    SHOWCASE_LEN,
    label_names_for_dataset,
    plot_channel_indices,
)
from acorn.eval.windowed import collect_stream_trial_predictions

PLOT_DATA_DIRNAME = "plot_data"


def _load_trial_target_dirs(
    loader, dataset_name: str, day_idx: int
) -> tuple[np.ndarray, np.ndarray] | None:
    if dataset_name == "Pop_PG_2021":
        return None
    if "CO" not in dataset_name and "Chewie" not in dataset_name:
        return None

    from acorn.utils.xds_path import ensure_xds_on_path

    ensure_xds_on_path()
    from xds import lab_data

    day_path = loader.get_dataset_day_file_path(day_idx, dataset_name)
    base_path, file_name = os.path.split(day_path)
    xds_data = lab_data(base_path, file_name)
    trial_idx = np.where(np.asarray(xds_data.trial_result) == "R")[0]
    return np.asarray(xds_data.trial_target_dir)[trial_idx], trial_idx


def _align_target_dirs_with_test_trials(
    loader,
    dataset_name: str,
    day_idx: int,
    n_test_trials: int,
) -> np.ndarray | None:
    result = _load_trial_target_dirs(loader, dataset_name, day_idx)
    if result is None:
        return None

    all_dirs, _ = result
    x_list, _ = loader.load_dataset_day(day_idx, dataset_name, stack=False)
    split_time = int(TRAIN_FRAC * sum(x.shape[0] for x in x_list))

    test_dirs = []
    cum = 0
    for i, x in enumerate(x_list):
        t_end = cum + x.shape[0]
        if cum >= split_time or (cum < split_time < t_end):
            test_dirs.append(float(all_dirs[i]))
        cum = t_end

    if len(test_dirs) != n_test_trials:
        return np.full(n_test_trials, np.nan, dtype=np.float64)
    return np.asarray(test_dirs, dtype=np.float64)


def _align_target_dirs_all_trials(
    loader,
    dataset_name: str,
    day_idx: int,
    n_trials: int,
) -> np.ndarray | None:
    result = _load_trial_target_dirs(loader, dataset_name, day_idx)
    if result is None:
        return None
    all_dirs, _ = result
    if len(all_dirs) < n_trials:
        padded: np.ndarray = np.full(n_trials, np.nan, dtype=np.float64)
        padded[: len(all_dirs)] = np.asarray(all_dirs, dtype=np.float64)
        return padded
    return np.asarray(all_dirs[:n_trials], dtype=np.float64)


def _pick_emg_showcase_trial(
    actuals: list[np.ndarray], channel_indices: list[int]
) -> tuple[int, int]:
    best_score, best_trial, best_start = -1.0, 0, 0
    for ti, actual in enumerate(actuals):
        if actual.shape[0] < SHOWCASE_LEN:
            continue
        activity = np.sum(np.abs(actual[:, channel_indices]), axis=1)
        for start in range(0, actual.shape[0] - SHOWCASE_LEN + 1, max(1, SHOWCASE_LEN // 4)):
            score = float(np.sum(activity[start : start + SHOWCASE_LEN]))
            if score > best_score:
                best_score, best_trial, best_start = score, ti, start
    return best_trial, best_start


def _day_npz_payload(
    actuals,
    preds,
    r2_overall,
    r2_per_dim,
    target_dirs,
    showcase_trial_idx,
    showcase_start,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "actual_trials": np.array(actuals, dtype=object),
        "pred_trials": np.array(preds, dtype=object),
        "r2_overall": np.float32(r2_overall),
        "r2_per_dim": r2_per_dim.astype(np.float32),
    }
    if target_dirs is not None:
        payload["target_dirs"] = target_dirs.astype(np.float64)
    if showcase_trial_idx is not None:
        payload["showcase_trial_idx"] = np.int32(showcase_trial_idx)
        payload["showcase_start"] = np.int32(showcase_start)
        payload["showcase_len"] = np.int32(SHOWCASE_LEN)
    return payload


def save_day_npz(path: Path, payload: dict[str, Any]) -> None:
    """Write one day's plot payload as a compressed ``.npz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def export_plot_data(
    encoder,
    decoder,
    loader,
    dataset_key: str,
    dataset_name: str,
    dayk_idx: int,
    device,
    out_dir: Path,
    xds_smooth: bool,
    train_day: int = 0,
) -> Path:
    """Dump day-0 / day-k trial predictions and a ``manifest.json`` under ``out_dir``."""
    plot_dir = out_dir / PLOT_DATA_DIRNAME
    plot_dir.mkdir(parents=True, exist_ok=True)

    cfg = PLOT_DEFAULTS[dataset_key]
    plot_type = cfg["plot_type"]

    train_trials_d0, test_trials_d0, *_ = load_day_trials(
        loader, dataset_name, train_day, xds_smooth=xds_smooth
    )
    train_trials_dk, test_trials_dk, *_ = load_day_trials(
        loader, dataset_name, dayk_idx, xds_smooth=xds_smooth
    )

    # Stream-windowed inference matches metrics.json (evaluate_r2). Per-trial
    # forwards under-estimate R² on short-trial reach days (e.g. Chewie CO) and
    # also produce worse directional trajectories than stream-sliced preds.
    preds_d0, actuals_d0, r2_d0, r2_dim_d0 = collect_stream_trial_predictions(
        encoder, decoder, test_trials_d0, device
    )
    preds_dk, actuals_dk, r2_dk, r2_dim_dk = collect_stream_trial_predictions(
        encoder, decoder, test_trials_dk, device
    )

    all_actuals_d0 = all_preds_d0 = all_actuals_dk = all_preds_dk = None
    all_dirs_d0 = all_dirs_dk = None
    if plot_type in ("co_reach", "rt_reach"):
        # Train/test streams separately so windows never cross the split.
        tr_p0, tr_a0, _, _ = collect_stream_trial_predictions(
            encoder, decoder, list(train_trials_d0), device
        )
        tr_pk, tr_ak, _, _ = collect_stream_trial_predictions(
            encoder, decoder, list(train_trials_dk), device
        )
        all_preds_d0 = list(tr_p0) + list(preds_d0)
        all_actuals_d0 = list(tr_a0) + list(actuals_d0)
        all_preds_dk = list(tr_pk) + list(preds_dk)
        all_actuals_dk = list(tr_ak) + list(actuals_dk)
        all_dirs_d0 = _align_target_dirs_all_trials(
            loader, dataset_name, train_day, len(all_actuals_d0)
        )
        all_dirs_dk = _align_target_dirs_all_trials(
            loader, dataset_name, dayk_idx, len(all_actuals_dk)
        )

    n_labels = actuals_d0[0].shape[1] if actuals_d0 else test_trials_d0[0][1].shape[1]
    label_names = label_names_for_dataset(dataset_key, n_labels)
    ch_indices, ch_display = plot_channel_indices(dataset_key, n_labels)

    target_dirs_d0 = _align_target_dirs_with_test_trials(
        loader, dataset_name, train_day, len(actuals_d0)
    )
    target_dirs_dk = _align_target_dirs_with_test_trials(
        loader, dataset_name, dayk_idx, len(actuals_dk)
    )

    showcase_trial_idx = showcase_start = None
    if plot_type == "emg" and actuals_d0:
        showcase_trial_idx, showcase_start = _pick_emg_showcase_trial(actuals_d0, ch_indices)

    def _save_day(tag, actuals, preds, r2, r2_dim, dirs, all_a=None, all_p=None, all_d=None):
        payload = _day_npz_payload(
            actuals, preds, r2, r2_dim, dirs, showcase_trial_idx, showcase_start
        )
        if all_a is not None:
            payload["all_actual_trials"] = np.array(all_a, dtype=object)
            payload["all_pred_trials"] = np.array(all_p, dtype=object)
            if all_d is not None:
                payload["all_target_dirs"] = all_d.astype(np.float64)
        save_day_npz(plot_dir / f"{tag}.npz", payload)

    _save_day(
        "day0",
        actuals_d0,
        preds_d0,
        r2_d0,
        r2_dim_d0,
        target_dirs_d0,
        all_actuals_d0,
        all_preds_d0,
        all_dirs_d0,
    )
    _save_day(
        "dayk",
        actuals_dk,
        preds_dk,
        r2_dk,
        r2_dim_dk,
        target_dirs_dk,
        all_actuals_dk,
        all_preds_dk,
        all_dirs_dk,
    )

    manifest = {
        "dataset_key": dataset_key,
        "dataset_name": dataset_name,
        "plot_type": plot_type,
        "panel": cfg["panel"],
        "title": cfg["title"],
        "train_day": train_day,
        "day0_idx": train_day,
        "dayk_idx": dayk_idx,
        "day0_label": loader.get_dataset_day_label(train_day, dataset_name),
        "dayk_label": loader.get_dataset_day_label(dayk_idx, dataset_name),
        "day0_filename": loader.get_dataset_day_filename(train_day, dataset_name),
        "dayk_filename": loader.get_dataset_day_filename(dayk_idx, dataset_name),
        "bin_size": BIN_SIZE,
        "label_names": label_names,
        "n_labels": n_labels,
        "plot_channel_indices": ch_indices,
        "plot_channel_display": ch_display,
        "pos_dims": cfg.get("pos_dims"),
        "r2_day0_overall": r2_d0,
        "r2_dayk_overall": r2_dk,
        "r2_day0_per_dim": r2_dim_d0.tolist() if r2_dim_d0.size else [],
        "r2_dayk_per_dim": r2_dim_dk.tolist() if r2_dim_dk.size else [],
        "example_trial_idx": showcase_trial_idx,
        "example_start_bin": showcase_start,
        "showcase_len": SHOWCASE_LEN,
    }
    (plot_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return plot_dir
