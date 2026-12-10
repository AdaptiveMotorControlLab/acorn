"""Time-contrastive sampler with a signed positive, and how the loaders and estimator pass it."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from cebra.distributions.continuous import TimeContrastive

from acorn.models.offset36_multi import Offset36MultiEncoder
from acorn.train.cebra_contrastive import build_cebra_loader, build_cebra_train_dataset
from acorn.train.cebra_ext import AcornCEBRA, SignedTimeContrastive
from acorn.train.cebra_fit import CebraFitTrainer

N = 20


def _draw(dist, n=4000):
    torch.manual_seed(0)
    dist.generator.manual_seed(0)
    ref = dist.sample_prior(n)
    return ref, dist.sample_conditional(ref)


def test_signed_prior_covers_every_sample_and_stays_in_range():
    ref, _ = _draw(SignedTimeContrastive(num_samples=N, time_offset=1, signed=True, device="cpu"))
    assert ref.min().item() == 0 and ref.max().item() == N - 1


def test_signed_offset_one_takes_the_neighbour_on_either_side():
    ref, pos = _draw(SignedTimeContrastive(num_samples=N, time_offset=1, signed=True, device="cpu"))
    interior = (ref >= 1) & (ref <= N - 2)
    diff = (pos - ref)[interior]
    assert set(diff.tolist()) == {-1, 1}
    assert set(pos[ref == 0].tolist()) == {0, 1}
    assert set(pos[ref == N - 1].tolist()) == {N - 2, N - 1}
    assert pos.min() >= 0 and pos.max() <= N - 1


def test_signed_larger_offset_draws_every_magnitude_and_both_signs():
    t = 3
    ref, pos = _draw(SignedTimeContrastive(num_samples=N, time_offset=t, signed=True, device="cpu"))
    inside = (ref >= t) & (ref <= N - 1 - t)
    diff = (pos - ref)[inside]
    assert set(diff.abs().tolist()) == {1, 2, 3}
    assert (diff > 0).any() and (diff < 0).any()
    assert pos.min() >= 0 and pos.max() <= N - 1


def test_signed_positive_respects_trial_borders():
    dist = SignedTimeContrastive(num_samples=N, time_offset=3, signed=True, device="cpu")
    trial_ids = torch.tensor([0] * 10 + [1] * 10)
    borders = torch.tensor([0, 10, 20])
    ref = dist.sample_prior(2000)
    pos = dist.sample_conditional(ref, trial_ids=trial_ids, trial_borders=borders)
    assert torch.equal(trial_ids[pos], trial_ids[ref])


def test_unsigned_sampler_is_forward_only():
    t = 2
    dist = SignedTimeContrastive(num_samples=N, time_offset=t, device="cpu")
    assert dist.signed is False
    ref, pos = _draw(dist)
    assert ref.max().item() <= N - 1 - t
    assert torch.equal(pos, ref + t)


def _dataset():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 5)).astype(np.float32)
    y = rng.standard_normal((50, 2)).astype(np.float32)
    offset = Offset36MultiEncoder(8, 4).get_offset()
    return build_cebra_train_dataset(x, y, offset, torch.device("cpu"))


def test_time_only_loader_is_signed_only_for_time_positive_both():
    both = build_cebra_loader(
        _dataset(), 8, 2, 1, conditional="time", is_cont=False, time_positive="both"
    )
    assert isinstance(both.distribution, TimeContrastive)
    assert both.distribution.signed is True
    default = build_cebra_loader(_dataset(), 8, 2, 1, conditional="time", is_cont=False)
    assert isinstance(default.distribution, TimeContrastive)
    assert default.distribution.signed is False


def test_estimator_signed_time_offsets_reach_the_time_only_loader():
    x = np.random.default_rng(0).standard_normal((50, 5)).astype(np.float32)
    for flag in (True, False):
        est = AcornCEBRA(model_architecture="offset1-model", batch_size=8, signed_time_offsets=flag)
        est.offset_ = est._compute_offset()
        est.device_ = "cpu"
        dataset, multi = est._prepare_data(x, ())
        loader, _ = est._prepare_loader(dataset, 2, multi)
        assert isinstance(loader.distribution, TimeContrastive)
        assert loader.distribution.signed is flag
    assert AcornCEBRA(model_architecture="offset1-model").signed_time_offsets is False


def test_fit_trainer_maps_time_positive_to_signed_time_offsets():
    def kwargs(args):
        trainer = CebraFitTrainer(None, {}, torch.device("cpu"), args)
        return trainer._cebra_kwargs(adv=False)["signed_time_offsets"]

    assert kwargs({"time_positive": "both"}) is True
    assert kwargs({"time_positive": "forward"}) is False
    assert kwargs({}) is False


def test_train_config_time_positive():
    from acorn import TrainConfig

    cfg = TrainConfig(dataset_keys=["perich_co_c_1"])
    assert cfg.time_positive == "forward"
    assert cfg.to_legacy_dict()["time_positive"] == "forward"
    both = TrainConfig(dataset_keys=["perich_co_c_1"], time_positive="both", conditional="time")
    assert both.to_legacy_dict()["time_positive"] == "both"
    with pytest.raises(ValueError):
        TrainConfig(dataset_keys=["perich_co_c_1"], time_positive="both", conditional="time_delta")
