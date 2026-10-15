"""Tiny end-to-end training runs: a seed fixes the result (the loss going down is in ``test_training_converges``).

They run on CPU with synthetic data in a few seconds. The datasets themselves are replaced by
in-memory arrays; everything else (encoder, contrastive sampling, adversarial steps, decoders,
metrics) is the real code.
"""

from __future__ import annotations

import pytest
import torch

import acorn.runners.multi_session as multi_session_runner
from acorn import AdvConfig, TrainConfig, train_model
from acorn.data.loader import DatasetLoader
from tests._helpers import memorizable_session, tiny_sequence_config

# ------------------------------------------------------------------------ determinism


def _motor_bundles(loader, dataset_keys, **_kwargs):
    generator = torch.Generator().manual_seed(123)
    return {
        key: {
            "dataset_key": key,
            "dataset_name": "synthetic",
            "dataset_group": "perich",  # no trial-level plot export
            "use_smooth": False,
            "xds_smooth": False,
            "n_neurons": 12,
            "num_days": 1,
            "showcase_unseen_day": 0,
            "train_x": torch.randn(160, 12, generator=generator),
            "train_y": torch.randn(160, 2, generator=generator),
            "test_x": torch.randn(40, 12, generator=generator),
            "test_y": torch.randn(40, 2, generator=generator),
            "n_labels": 2,
            "zscore": False,
        }
        for key in dataset_keys
    }


def _train_motor(monkeypatch, seed: int):
    monkeypatch.setattr(multi_session_runner, "build_session_bundles", _motor_bundles)
    config = TrainConfig(
        dataset_keys=["perich_co_c_1"],
        seed=seed,
        n_batch=6,
        n_decoder_batches=2,
        batch_size=16,
        window=32,
        hidden_dim=16,
        embedding_dim=8,
        encoder_val_checkpoint=False,
        decoder_val_checkpoint=False,
        adv=AdvConfig(steps=2),
        device="cpu",
    )
    DatasetLoader.reset()  # the loader is a singleton bound to the per-test data directory
    try:
        return train_model(config)
    finally:
        DatasetLoader.reset()


def _fingerprint(result):
    scores = result.metrics["per_dataset"]["perich_co_c_1"]
    weights = [value.clone() for value in result.model.state_dict().values()]
    losses = [row["losses"] for row in result.history if row["phase"] == "encoder_step"]
    return scores["r2_train"], scores["r2_seen_test"], losses, weights


@pytest.fixture
def pinned_samplers(monkeypatch):
    """Give the vendored CEBRA samplers a fixed seed.

    ``HasGenerator`` draws an OS-entropy seed whatever seed it is given (as in upstream CEBRA),
    so contrastive batches are not controlled by ``TrainConfig.seed``. Pinning it isolates the
    rest of the pipeline.
    """
    from acorn._vendor.cebra.distributions.base import HasGenerator
    from acorn._vendor.cebra.io import HasDevice

    def init(self, device, seed=None):
        HasDevice.__init__(self, device=device)
        self._device = device
        self._seed = 1234

    monkeypatch.setattr(HasGenerator, "__init__", init)


def test_the_same_seed_gives_identical_motor_results_and_another_seed_does_not(
    monkeypatch, pinned_samplers
):
    first = _fingerprint(_train_motor(monkeypatch, seed=7))
    second = _fingerprint(_train_motor(monkeypatch, seed=7))
    assert first[:3] == second[:3]
    for a, b in zip(first[3], second[3], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    other = _fingerprint(_train_motor(monkeypatch, seed=8))
    assert first[2] != other[2]


@pytest.mark.xfail(
    strict=True,
    reason="vendored CEBRA samplers ignore the seed (HasGenerator draws an OS-entropy seed), "
    "so contrastive batches differ between runs with the same TrainConfig.seed",
)
def test_the_same_seed_reproduces_motor_training_without_pinning_the_samplers(monkeypatch):
    first = _fingerprint(_train_motor(monkeypatch, seed=7))
    second = _fingerprint(_train_motor(monkeypatch, seed=7))
    assert first[2] == second[2]


def _train_language(monkeypatch, seed: int):
    session = memorizable_session()
    monkeypatch.setattr("acorn.runners.sequence.load_sequence_session", lambda *a, **k: session)
    return train_model(tiny_sequence_config(n_batch=4, seed=seed))


def test_the_same_seed_gives_identical_language_results(monkeypatch):
    seed = 3
    first = _train_language(monkeypatch, seed)
    second = _train_language(monkeypatch, seed)
    assert first.metrics["cer_mean"] == second.metrics["cer_mean"]
    losses = lambda result: [  # noqa: E731
        row["losses"] for row in result.history if row["phase"] == "ctc_step"
    ]
    assert losses(first) == losses(second)
    other = _train_language(monkeypatch, seed + 1)
    assert losses(other) != losses(first)
