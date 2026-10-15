"""Tiny CPU tests for generic Gaussian noise and consistency lists."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from acorn.eval.noise import add_gaussian_noise


def test_add_gaussian_noise_is_seeded_iid_noise_of_the_requested_scale():
    x = torch.zeros(4000, 3)
    noisy = add_gaussian_noise(x, 0.5, seed=0)
    assert noisy.shape == x.shape
    assert torch.equal(noisy, add_gaussian_noise(x, 0.5, seed=0))  # same seed, same noise
    assert not torch.equal(noisy, add_gaussian_noise(x, 0.5, seed=1))
    assert float(noisy.std()) == pytest.approx(0.5, rel=0.05)
    assert float(noisy.mean().abs()) < 0.05
    as_numpy = add_gaussian_noise(np.zeros((8, 3)), 0.5, seed=0)
    assert isinstance(as_numpy, np.ndarray)  # the container type is preserved


def test_session_consistency_score_no_vstack(monkeypatch):
    from acorn.eval import consistency as cons

    captured = {}

    def _fake(**kwargs):
        captured.update(kwargs)
        return np.array([1.0]), [("a", "b")], ["a", "b"]

    monkeypatch.setattr("acorn._vendor.cebra.integrations.sklearn.metrics.consistency_score", _fake)
    e1 = np.ones((4, 2))
    e2 = np.ones((5, 2))
    cons.session_consistency_score([e1, e2], [np.zeros(4), np.zeros(5)], dataset_ids=["a", "b"])
    assert captured["embeddings"][0].shape == (4, 2)
    assert captured["embeddings"][1].shape == (5, 2)
