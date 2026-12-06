"""CEBRA-style contrastive batch sampling: time-contrastive vs behaviour-guided (time_delta)."""

from __future__ import annotations

import numpy as np
import torch

from acorn.models.offset36_multi import Offset36MultiEncoder
from acorn.train.cebra_contrastive import build_cebra_loader, build_cebra_train_dataset

BATCH = 8


def _dataset():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((80, 6)).astype(np.float32)
    y = rng.standard_normal((80, 2)).astype(np.float32)
    offset = Offset36MultiEncoder(8, 4).get_offset()
    return build_cebra_train_dataset(x, y, offset, torch.device("cpu"))


def _sampler(loader) -> str:
    return type(loader.distribution).__name__


def test_time_conditional_samples_by_time_even_when_labels_are_attached():
    dataset = _dataset()
    assert dataset.continuous_index is not None
    loader = build_cebra_loader(dataset, BATCH, 2, 1, conditional="time", is_cont=False)
    assert loader.conditional == "time"
    assert _sampler(loader) == "SignedTimeContrastive"
    assert loader.distribution.signed is False
    assert next(iter(loader)).reference.shape[0] == BATCH


def test_time_delta_conditional_uses_the_labels():
    loader = build_cebra_loader(_dataset(), BATCH, 2, 1, conditional="time_delta", is_cont=None)
    assert loader.conditional == "time_delta"
    assert _sampler(loader) == "TimedeltaDistribution"
    assert next(iter(loader)).reference.shape[0] == BATCH


def test_is_cont_false_overrides_time_delta():
    """Self-supervised runs keep labels on the dataset but must not use them to sample."""
    loader = build_cebra_loader(_dataset(), BATCH, 2, 1, conditional="time_delta", is_cont=False)
    assert loader.conditional == "time"
    assert _sampler(loader) == "SignedTimeContrastive"
