"""Perich/hippocampus keys use group loaders instead of XDS ``load_day_split``."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from acorn.data.registry import get_dataset
from acorn.runners.multi_session import (
    _load_group_arrays,
    build_session_bundles,
    skip_plot_export,
)


def test_skip_plot_export_for_perich_and_hippo():
    assert skip_plot_export(get_dataset("perich_co_c_1")) is True
    assert skip_plot_export(get_dataset("hippo_achilles")) is True
    assert skip_plot_export(get_dataset("iw_j")) is False
    assert skip_plot_export(get_dataset("co_m")) is False


def _arrays(n_train, n_test, n_neurons, n_labels, *, full=False):
    arrays = {
        "train_x": np.ones((n_train, n_neurons), dtype=np.float32),
        "train_y": np.ones((n_train, n_labels), dtype=np.float32),
        "test_x": np.ones((n_test, n_neurons), dtype=np.float32),
        "test_y": np.ones((n_test, n_labels), dtype=np.float32),
    }
    if full:  # hippocampus keeps the whole recording for the decoder windows
        arrays["full_x"] = np.ones((n_train + n_test, n_neurons), dtype=np.float32)
        arrays["full_y"] = np.ones((n_train + n_test, n_labels), dtype=np.float32)
    return arrays


@pytest.mark.parametrize(
    ("key", "group", "arrays"),
    [
        ("perich_co_c_1", "perich", _arrays(10, 4, 3, 6)),
        ("hippo_buddy", "hippo", _arrays(8, 2, 2, 2, full=True)),
    ],
)
def test_build_session_bundles_group_keys_skip_load_day_split(monkeypatch, key, group, arrays):
    seen = {}

    def _fake_group(spec, assume_yes=False, zscore=True):
        assert spec.dataset_group == group
        seen["zscore"] = zscore
        return arrays

    def _fake_day_split(*_a, **_k):
        raise AssertionError("load_day_split must not run for Perich/hippocampus keys")

    monkeypatch.setattr("acorn.runners.multi_session._load_group_arrays", _fake_group)
    monkeypatch.setattr("acorn.runners.multi_session.load_day_split", _fake_day_split)
    bundle = build_session_bundles(loader=None, dataset_keys=[key], zscore=False)[key]
    assert seen["zscore"] is False  # the flag reaches the group loader ...
    assert bundle["zscore"] is False  # ... and is recorded on the bundle
    assert bundle["num_days"] == 1
    assert bundle["dataset_group"] == group
    assert bundle["n_neurons"] == arrays["train_x"].shape[1]
    assert bundle["n_labels"] == arrays["train_y"].shape[1]
    assert isinstance(bundle["train_x"], torch.Tensor)
    if group == "hippo":
        assert bundle["full_x"].shape == arrays["full_x"].shape


def test_load_group_arrays_dispatches_by_group_and_forwards_zscore(monkeypatch):
    seen = {}

    def _loader(group):
        def load(spec, assume_yes=False, zscore=True):
            seen[group] = zscore
            return {"group": group, "key": spec.key}

        return load

    monkeypatch.setattr("acorn.data.groups.perich.load.load_perich_session", _loader("perich"))
    monkeypatch.setattr("acorn.data.groups.hippo.load.load_hippo_session", _loader("hippo"))
    perich = _load_group_arrays(get_dataset("perich_rt_t_2"), zscore=False)
    hippo = _load_group_arrays(get_dataset("hippo_gatsby"), zscore=False)
    assert perich == {"group": "perich", "key": "perich_rt_t_2"}
    assert hippo == {"group": "hippo", "key": "hippo_gatsby"}
    assert seen == {"perich": False, "hippo": False}
