"""Seen and unseen days: unseen days never train anything, and z-scoring does not leak.

The encoder and the decoders are trained on the first recording day of a dataset (the seen
day, split 80/20 in time into train and seen-day test). Every later day is an unseen day: it
is only scored. A fake loader marks each unseen day with a large offset so any leak of unseen
samples into a training array is easy to see.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from sklearn.metrics import r2_score

from acorn.data.splits import (
    TRAIN_FRAC,
    _zscore_spikes,
    _zscore_stats,
    load_day_trials,
)
from acorn.eval import decoder_probe
from acorn.runners.multi_session import TRAIN_DAY, build_session_bundles

KEY = "iw_j"  # a motor dataset with a 96-channel spike input
N_NEURONS = 96
N_BINS = 100
UNSEEN_OFFSET = 1000.0
CPU = torch.device("cpu")


class _DayLoader:
    """Recording days as arrays: day ``d`` is shifted by ``d * UNSEEN_OFFSET``.

    Labels hold the bin index plus ``10_000 * d``, so a split can be checked bin by bin.
    """

    def __init__(self, n_days: int = 3, late_shift: float = 0.0):
        self.n_days = n_days
        self.late_shift = late_shift  # added to the second half of the seen day
        self.events: list[tuple[str, int]] = []

    def get_dataset_num_days(self, dataset_name: str) -> int:
        return self.n_days

    def load_dataset_day(self, day_idx, dataset_name, stack=True, xds_smooth=True):
        self.events.append(("load", day_idx))
        rng = np.random.default_rng(day_idx)
        x = rng.normal(size=(N_BINS, N_NEURONS)) + UNSEEN_OFFSET * day_idx
        if day_idx == TRAIN_DAY:
            x[int(TRAIN_FRAC * N_BINS) :] += self.late_shift
        y = np.arange(N_BINS, dtype=np.float64)[:, None] + 10_000.0 * day_idx
        return x.astype(np.float32), y.astype(np.float32)


def _bundle(loader: _DayLoader, zscore: bool = False) -> dict:
    return build_session_bundles(loader, [KEY], zscore=zscore)[KEY]


def test_the_training_data_is_the_seen_day_split_80_20_in_time():
    bundle = _bundle(_DayLoader())
    n_train = int(TRAIN_FRAC * N_BINS)
    assert bundle["train_x"].shape[0] == n_train
    assert bundle["test_x"].shape[0] == N_BINS - n_train
    # Labels carry the bin index of day 0: train is the first block, test the block after it.
    assert bundle["train_y"][:, 0].tolist() == list(range(n_train))
    assert bundle["test_y"][:, 0].tolist() == list(range(n_train, N_BINS))


def test_building_the_bundles_reads_only_the_seen_day():
    loader = _DayLoader(n_days=4)
    bundle = _bundle(loader)
    assert loader.events == [("load", TRAIN_DAY)]
    assert bundle["num_days"] == 4
    for name in ("train_x", "test_x"):
        assert float(bundle[name].abs().max()) < UNSEEN_OFFSET / 10, f"unseen samples in {name}"
    for name in ("train_y", "test_y"):
        assert float(bundle[name].max()) < 10_000.0, f"unseen labels in {name}"


class _FakeEncoder(nn.Module):
    """Keeps the first 8 channels, which is all the probe decoders need here."""

    def transform(self, x, session_key):
        return x[:, :8]

    def set_session_decoder(self, session_key, decoder):
        self._decoders = {session_key: decoder}


class _LeastSquaresDecoder:
    """Minimal decoder with the probe's interface: a linear map fitted in closed form."""

    best_epoch_ = 1
    best_val_r2_ = float("nan")

    def __init__(self, embedding_dim, n_labels, **_ignored):
        self.n_labels = n_labels

    def to(self, device):
        return self

    def fit(self, embeddings, labels, **_ignored):
        ones = torch.ones(embeddings.shape[0], 1)
        self.weights = torch.linalg.lstsq(torch.cat([embeddings, ones], dim=1), labels).solution

    def score(self, embeddings, labels, device):
        ones = torch.ones(embeddings.shape[0], 1)
        prediction = torch.cat([embeddings, ones], dim=1) @ self.weights
        return float(r2_score(labels.numpy(), prediction.numpy()))


def _run_probe(loader: _DayLoader, monkeypatch, zscore: bool = False):
    """Run the real decoder probe and record what each decoder was trained on."""
    trained_on: list[torch.Tensor] = []
    real_train = decoder_probe.train_session_decoder

    def spy(model, session_key, train_x, *args, **kwargs):
        loader.events.append(("train_decoder", -1))
        trained_on.append(train_x)
        return real_train(model, session_key, train_x, *args, **kwargs)

    monkeypatch.setattr(decoder_probe, "train_session_decoder", spy)
    bundles = build_session_bundles(loader, [KEY], zscore=zscore)
    metrics = decoder_probe.evaluate_embedding_decoders(
        _FakeEncoder(),
        loader,
        bundles,
        CPU,
        n_decoder_steps=2,
        seed=0,
        decoder_val_checkpoint=False,
        decoder_cls=_LeastSquaresDecoder,
        embedding_dim=8,
    )
    return metrics[KEY], trained_on


def test_unseen_days_are_scored_but_never_used_to_train_a_decoder(monkeypatch):
    loader = _DayLoader(n_days=3)
    metrics, trained_on = _run_probe(loader, monkeypatch)

    assert sorted(metrics["r2_unseen"]) == [1, 2]
    assert np.isfinite(metrics["r2_mean_unseen"])
    assert len(trained_on) == 1
    assert float(trained_on[0].abs().max()) < UNSEEN_OFFSET / 10  # day 0 only

    train_at = loader.events.index(("train_decoder", -1))
    unseen_loads = [
        i for i, event in enumerate(loader.events) if event in {("load", 1), ("load", 2)}
    ]
    assert unseen_loads, "the unseen days were never scored"
    assert min(unseen_loads) > train_at, "an unseen day was read before the decoder was trained"


def test_a_single_day_dataset_has_no_unseen_scores(monkeypatch):
    metrics, _ = _run_probe(_DayLoader(n_days=1), monkeypatch)
    assert metrics["r2_unseen"] == {}
    assert np.isnan(metrics["r2_mean_unseen"])
    assert metrics["r2_all_days"] == pytest.approx(metrics["r2_seen_test"])


@pytest.mark.parametrize("late_shift", [0.0, 50.0])
def test_zscore_statistics_come_from_the_training_split_only(late_shift):
    bundle = _bundle(_DayLoader(late_shift=late_shift), zscore=True)
    train_x, test_x = bundle["train_x"], bundle["test_x"]
    # The training split is standardized with its own statistics ...
    assert float(train_x.mean(dim=0).abs().max()) < 1e-4
    assert float(train_x.std(dim=0, unbiased=False).mean()) == pytest.approx(1.0, abs=1e-3)
    # ... and the test split is shifted by exactly the training statistics: a test half that
    # drifts upward stays high instead of being re-centred to zero.
    assert float(test_x.mean()) == pytest.approx(late_shift, rel=0.1, abs=0.2)


def test_changing_the_test_split_does_not_change_the_standardized_training_split():
    quiet = _bundle(_DayLoader(late_shift=0.0), zscore=True)
    drifting = _bundle(_DayLoader(late_shift=500.0), zscore=True)
    torch.testing.assert_close(quiet["train_x"], drifting["train_x"])
    assert not torch.allclose(quiet["test_x"], drifting["test_x"])


def test_zscore_off_leaves_the_spike_counts_untouched():
    loader = _DayLoader()
    bundle = _bundle(loader)
    raw_x, _ = _DayLoader().load_dataset_day(TRAIN_DAY, "x")
    n_train = int(TRAIN_FRAC * N_BINS)
    np.testing.assert_allclose(bundle["train_x"].numpy(), raw_x[:n_train])
    np.testing.assert_allclose(bundle["test_x"].numpy(), raw_x[n_train:])


def test_zscore_stats_flag_constant_channels_as_low_variance():
    x = torch.ones(100, 3)
    x[:, 1] = torch.linspace(0, 10, 100)
    mean, _std, low_var = _zscore_stats(x)
    assert mean.shape == (1, 3)
    assert bool(low_var[0].item()) is True  # constant channel
    assert bool(low_var[1].item()) is False


def test_zscore_spikes_zeros_low_variance_channels():
    x = torch.randn(50, 2)
    mean = x.mean(0, keepdim=True)
    std = torch.ones(1, 2)
    low_var = torch.tensor([True, False])
    out = _zscore_spikes(x.clone(), mean, std, low_var)
    assert torch.all(out[:, 0] == 0.0)
    assert not torch.all(out[:, 1] == 0.0)


class _FakeTrialLoader:
    """Serves one day as a list of trials (``stack=False``) or one stacked array."""

    def __init__(self, x_list, y_list):
        self.x_list = x_list
        self.y_list = y_list

    def load_dataset_day(self, day_idx, dataset_name, stack=True, xds_smooth=True):
        if stack:
            return np.vstack(self.x_list), np.vstack(self.y_list)
        return list(self.x_list), list(self.y_list)


def test_load_day_trials_splits_on_cumulative_time():
    # 30 + 30 + 40 bins = 100; split at 80 -> first two trials train, last trial split 20/20.
    x_list = [
        np.ones((30, 2), dtype=np.float32),
        np.ones((30, 2), dtype=np.float32) * 2,
        np.ones((40, 2), dtype=np.float32) * 3,
    ]
    y_list = [np.full((x.shape[0], 1), i, dtype=np.float32) for i, x in enumerate(x_list)]
    loader = _FakeTrialLoader(x_list, y_list)
    train_trials, test_trials, train_x, train_y, test_x, test_y = load_day_trials(
        loader, "fake", 0, zscore=False
    )
    assert [t[0].shape[0] for t in train_trials] == [30, 30, 20]
    assert [t[0].shape[0] for t in test_trials] == [20]
    assert train_x.shape[0] == 80
    assert test_x.shape[0] == 20
    assert float(train_y[-1, 0]) == 2.0
    assert float(test_y[0, 0]) == 2.0


def test_load_day_trials_zscore_zeros_constant_train_channel():
    x_list = [
        np.stack([np.ones(50), np.linspace(0, 1, 50)], axis=1).astype(np.float32),
        np.stack([np.ones(50), np.linspace(1, 2, 50)], axis=1).astype(np.float32),
    ]
    y_list = [np.zeros((50, 1), dtype=np.float32), np.zeros((50, 1), dtype=np.float32)]
    loader = _FakeTrialLoader(x_list, y_list)
    _, _, train_x, _, test_x, _ = load_day_trials(loader, "fake", 0, zscore=True)
    assert torch.allclose(train_x[:, 0], torch.zeros(train_x.shape[0]))
    assert torch.allclose(test_x[:, 0], torch.zeros(test_x.shape[0]))


def test_the_macaque_feature_count_is_inferred_from_the_data(monkeypatch):
    t, n = 20, 96
    arrays = (torch.randn(t, n), torch.randn(t, n), torch.randn(t, 2), torch.randn(t, 2))
    monkeypatch.setattr("acorn.runners.multi_session.load_day_split", lambda *a, **k: arrays)

    class FakeLoader:
        def get_dataset_num_days(self, _name):
            return 2

    bundles = build_session_bundles(FakeLoader(), ["iw_j", "co_m", "rt_m", "pg_p"])
    assert {key: bundle["n_neurons"] for key, bundle in bundles.items()} == {
        "iw_j": 96,
        "co_m": 96,
        "rt_m": 96,
        "pg_p": 96,
    }
