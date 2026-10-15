"""Plot-export helpers: split alignment, showcase pick, npz/manifest smoke."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from acorn.data.splits import load_day_trials
from acorn.eval.plot_config import EMG_SHOWCASE, RTM_TRIAL_INDICES
from acorn.eval.plot_export import (
    _align_target_dirs_all_trials,
    _align_target_dirs_with_test_trials,
    _day_npz_payload,
    export_plot_data,
)
from acorn.io import save_day_npz


class _IdentityEncoder(nn.Module):
    def forward(self, x, lengths):
        return x, lengths

    def eval(self):
        return super().eval()


class _IdentityDecoder(nn.Module):
    def forward(self, embs, lengths=None):
        return embs

    def eval(self):
        return super().eval()


class _FakeLoader:
    def __init__(self, x_list, y_list):
        self.x_list = x_list
        self.y_list = y_list

    def load_dataset_day(self, day_idx, dataset_name, stack=True, xds_smooth=True):
        if stack:
            return np.vstack(self.x_list), np.vstack(self.y_list)
        return list(self.x_list), list(self.y_list)

    def get_dataset_day_label(self, day_idx, dataset_name):
        return day_idx * 10

    def get_dataset_day_filename(self, day_idx, dataset_name):
        return f"day_{day_idx}.mat"


def test_align_test_dirs_matches_load_day_trials_count(monkeypatch):
    x_list = [np.ones((30, 2)), np.ones((30, 2)), np.ones((40, 2))]
    y_list = [np.zeros((30, 2)), np.zeros((30, 2)), np.zeros((40, 2))]
    dirs = np.array([0.0, 90.0, 180.0])
    loader = _FakeLoader(x_list, y_list)
    monkeypatch.setattr(
        "acorn.eval.plot_export._load_trial_target_dirs",
        lambda *_a, **_k: (dirs, np.arange(3)),
    )
    _, test_trials, *_ = load_day_trials(loader, "Mihili_CO_2014_raw", 0, zscore=False)
    aligned = _align_target_dirs_with_test_trials(loader, "Mihili_CO_2014_raw", 0, len(test_trials))
    assert aligned is not None
    assert aligned.shape[0] == len(test_trials)


def test_align_all_dirs_pads_when_short(monkeypatch):
    loader = _FakeLoader([np.ones((5, 2))], [np.zeros((5, 2))])
    monkeypatch.setattr(
        "acorn.eval.plot_export._load_trial_target_dirs",
        lambda *_a, **_k: (np.array([1.0, 2.0]), np.array([0, 1])),
    )
    out = _align_target_dirs_all_trials(loader, "Mihili_CO_2014_raw", 0, 4)
    assert out is not None
    assert out.shape == (4,)
    assert np.isnan(out[2])


def test_save_day_npz_roundtrip(tmp_path):
    payload = _day_npz_payload(
        [np.ones((4, 2))],
        [np.zeros((4, 2))],
        0.5,
        np.array([0.4, 0.6]),
        np.array([45.0]),
        0,
        1,
    )
    path = tmp_path / "seen.npz"
    save_day_npz(path, payload)
    loaded = np.load(path, allow_pickle=True)
    assert float(loaded["r2_overall"]) == 0.5
    assert int(loaded["showcase_trial_idx"]) == 0


def _patch_export(monkeypatch, train_trials, test_trials, collect=None):
    """Replace the data access of ``export_plot_data`` with in-memory trials."""
    monkeypatch.setattr(
        "acorn.eval.plot_export.load_day_trials",
        lambda *_a, **_k: (train_trials, test_trials, None, None, None, None),
    )
    if collect is not None:
        monkeypatch.setattr("acorn.eval.plot_export.collect_stream_trial_predictions", collect)
    for aligner in ("_align_target_dirs_with_test_trials", "_align_target_dirs_all_trials"):
        monkeypatch.setattr(f"acorn.eval.plot_export.{aligner}", lambda *_a, **_k: None)


def _export(key, dataset_name, *, xds_smooth=False, **kwargs):
    return export_plot_data(
        _IdentityEncoder(),
        _IdentityDecoder(),
        _FakeLoader([], []),
        key,
        dataset_name,
        unseen_day_idx=1,
        device=torch.device("cpu"),
        xds_smooth=xds_smooth,
        train_day=0,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("key", "dataset_name", "n_labels", "channel", "showcase_len"),
    [
        ("iw_j", "Jango_ISO_2015_raw", 7, "FCR", 40),
        ("pg_p", "Pop_PG_2021", 11, "EPM", 50),
    ],
)
def test_export_plot_data_returns_the_emg_showcase_payload(
    monkeypatch, key, dataset_name, n_labels, channel, showcase_len
):
    trial = (torch.randn(256, n_labels), torch.randn(256, n_labels))
    _patch_export(monkeypatch, [trial, trial], [trial])
    payload = _export(key, dataset_name)
    manifest = payload["manifest"]
    assert manifest["dataset_key"] == key
    assert manifest["plot_type"] == "emg"
    assert manifest["plot_channel_display"] == [channel]
    assert len(manifest["plot_channel_indices"]) == 1
    assert manifest["showcase_len"] == showcase_len
    for split in ("seen", "unseen"):
        assert "actual_trials" in payload[split]
        assert int(payload[split]["showcase_trial_idx"]) == EMG_SHOWCASE[key][split][0]
    assert int(payload["seen"]["showcase_len"]) == showcase_len
    assert int(payload["seen"]["showcase_start"]) == EMG_SHOWCASE[key]["seen"][1]


def test_export_plot_data_forwards_window_size(monkeypatch):
    seen: list[int] = []

    def _fake_collect(encoder, decoder, trials, device, window_size=256):
        seen.append(window_size)
        n_labels = 7
        preds = [torch.zeros(256, n_labels).numpy() for _ in trials]
        actuals = [torch.zeros(256, n_labels).numpy() for _ in trials]
        return preds, actuals, 0.0, torch.zeros(n_labels).numpy()

    trial = (torch.zeros(256, 7), torch.zeros(256, 7))
    _patch_export(monkeypatch, [trial], [trial], collect=_fake_collect)
    _export("iw_j", "Jango_ISO_2015_raw", window_size=64)
    assert seen
    assert all(value == 64 for value in seen)


def _fake_rtm_collect(encoder, decoder, trials, device, window_size=256):
    actuals = [t[1].detach().cpu().numpy() for t in trials]
    preds = [actual + 3.0 for actual in actuals]
    n_labels = actuals[0].shape[1] if actuals else 2
    return preds, actuals, 0.1, np.zeros(n_labels)


def _cursor_trial(offset: float):
    n_labels = 6
    y = torch.arange(32, dtype=torch.float32).unsqueeze(1).repeat(1, n_labels) + offset
    x = torch.zeros(32, n_labels)
    return x, y


def test_export_stores_fixed_plot_trial_indices_for_rt_m_only(monkeypatch):
    train_trials = [_cursor_trial(0.0), _cursor_trial(1.0)]
    test_trials = [_cursor_trial(float(i)) for i in range(8)]
    _patch_export(monkeypatch, train_trials, test_trials, collect=_fake_rtm_collect)

    rt_m = _export("rt_m", "Mihili_RT_2013_2014_raw")
    assert [int(i) for i in rt_m["seen"]["plot_trial_indices"]] == list(RTM_TRIAL_INDICES["seen"])
    assert [int(i) for i in rt_m["unseen"]["plot_trial_indices"]] == list(
        RTM_TRIAL_INDICES["unseen"]
    )
    assert "plot_trial_indices" not in rt_m["manifest"]

    co_m = _export("co_m", "Mihili_CO_2014_raw")
    assert "plot_trial_indices" not in co_m["seen"]
    assert "plot_trial_indices" not in co_m["unseen"]
