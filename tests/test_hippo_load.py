"""Hippocampus joblib split: ``int(0.8 * T)`` and ``position[:, :2]``."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from acorn.data.groups.hippo import HIPPO_SPECS
from acorn.data.groups.hippo.load import load_hippo_session, split_hippo_arrays
from acorn.data.groups.normalize import zscore_spikes_independent


def test_split_hippo_arrays_keeps_full_t_and_xy():
    spikes = np.arange(10 * 3, dtype=np.float64).reshape(10, 3)
    position = np.column_stack(
        [
            np.arange(10, dtype=np.float64),
            np.arange(10, dtype=np.float64) * 2,
            np.arange(10, dtype=np.float64) * 3,
        ]
    )
    arrays = split_hippo_arrays(spikes, position)
    split_idx = int(0.8 * 10)
    assert split_idx == 8
    np.testing.assert_array_equal(arrays["train_x"], spikes[:8])
    np.testing.assert_array_equal(arrays["test_x"], spikes[8:])
    np.testing.assert_array_equal(arrays["train_y"], position[:8, :2])
    np.testing.assert_array_equal(arrays["test_y"], position[8:, :2])
    np.testing.assert_array_equal(arrays["full_x"], spikes)
    np.testing.assert_array_equal(arrays["full_y"], position[:, :2])
    assert arrays["train_y"].shape[1] == 2
    assert arrays["full_y"].shape[1] == 2


def test_load_hippo_session_from_tiny_jl(tmp_path):
    spikes = np.arange(10 * 2, dtype=np.float64).reshape(10, 2)
    position = np.column_stack(
        [
            np.arange(10, dtype=np.float64),
            np.arange(10, dtype=np.float64) + 1,
            np.full(10, 99.0),
        ]
    )
    spec = HIPPO_SPECS["hippo_achilles"]
    dest = tmp_path / "hippo" / "achilles.jl"
    dest.parent.mkdir(parents=True)
    joblib.dump({"spikes": spikes, "position": position}, dest)
    loaded = load_hippo_session(spec, assume_yes=True, data_dir=tmp_path, zscore=False)
    np.testing.assert_allclose(loaded["train_x"], spikes[:8])
    np.testing.assert_allclose(loaded["test_x"], spikes[8:])
    np.testing.assert_allclose(loaded["train_y"], position[:8, :2])
    np.testing.assert_allclose(loaded["full_x"], spikes)
    np.testing.assert_allclose(loaded["full_y"], position[:, :2])
    assert 99.0 not in loaded["full_y"]

    zscored = load_hippo_session(spec, assume_yes=True, data_dir=tmp_path, zscore=True)
    expect_train, expect_test = zscore_spikes_independent(spikes[:8], spikes[8:])
    np.testing.assert_allclose(zscored["train_x"], expect_train.astype(np.float32))
    np.testing.assert_allclose(zscored["test_x"], expect_test.astype(np.float32))
    np.testing.assert_allclose(zscored["full_x"], spikes.astype(np.float32))


def test_hippo_all_from_full_no_split_frac():
    from acorn.data.groups.hippo.load import hippo_all_from_full

    spikes = np.arange(10 * 2, dtype=np.float64).reshape(10, 2)
    labels = np.arange(10 * 2, dtype=np.float64).reshape(10, 2)
    out = hippo_all_from_full(spikes, labels)
    assert out["train_x"].shape[0] == 10
    assert out["test_x"].shape[0] == 10


def test_ensure_hippo_jl_uses_cebra_downloader(tmp_path, monkeypatch):
    from acorn.data.groups.hippo import HIPPO_SPECS
    from acorn.data.groups.hippo.load import ensure_hippo_jl

    called = {}

    def fake_download(*, url, expected_checksum, location, file_name):
        called["url"] = url
        called["checksum"] = expected_checksum
        called["file_name"] = file_name
        dest = Path(location) / file_name
        dest.write_bytes(b"jl")
        return dest

    monkeypatch.setattr(
        "acorn._vendor.cebra.data.assets.download_file_with_progress_bar", fake_download
    )
    path = ensure_hippo_jl(HIPPO_SPECS["hippo_achilles"], assume_yes=True, data_dir=tmp_path)
    assert path.name == "achilles.jl"
    assert path.read_bytes() == b"jl"
    assert called["url"] == HIPPO_SPECS["hippo_achilles"].http_url
    assert len(called["checksum"]) == 32  # md5 of the archive is checked on download
    assert called["file_name"] == "achilles.jl"
