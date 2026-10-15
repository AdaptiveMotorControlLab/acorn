"""CPU smoke tests for post-hoc embedding decoder probes."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from acorn.eval.decoder_probe import (
    encode_full_trajectory,
    evaluate_embedding_decoders,
    train_session_decoder,
)
from acorn.models.decoder_base import BaseGRUDecoder

# Probe decoders default to a 512-unit, 2-layer GRU: shrink it so the smoke tests stay fast.
_SMALL = {"layers": 1, "batch_size": 4}


class _FakeEncoderModel(nn.Module):
    def transform(self, x, session_key):
        return x

    def set_session_decoder(self, session_key, decoder):
        self._decoders = {session_key: decoder}


def _fit(model, n_rows, **kwargs):
    """Train a probe decoder on random 8-d embeddings with a small GRU."""
    options = {
        "n_labels": 2,
        "device": torch.device("cpu"),
        "n_steps": 4,
        "seed": 0,
        "use_val_checkpoint": False,
        "decoder_cls": BaseGRUDecoder,
        "embedding_dim": 8,
        "window_size": 16,
        "decoder_kwargs": _SMALL,
    }
    options.update(kwargs)
    return train_session_decoder(
        model, "s", torch.randn(n_rows, 8), torch.randn(n_rows, 2), **options
    )


def test_encode_full_trajectory_restores_train_mode():
    model = _FakeEncoderModel()
    model.train()
    x = torch.randn(16, 8)
    out = encode_full_trajectory(model, "s", x, torch.device("cpu"))
    assert out.shape == (16, 8)
    assert model.training is True


def test_train_session_decoder_fixed_steps_and_window_size():
    dec = _fit(_FakeEncoderModel(), 64, n_steps=3, window_size=32)
    assert dec.best_epoch_ == 3
    assert dec.window_size == 32
    score = dec.score(torch.randn(64, 8), torch.randn(64, 2), torch.device("cpu"))
    assert isinstance(score, float)
    assert math.isfinite(score)


def test_evaluate_embedding_decoders_single_day_keeps_the_decoder_in_memory(monkeypatch, tmp_path):
    def _boom(*_a, **_k):
        raise AssertionError("load_day_split must not run when num_days==1")

    monkeypatch.setattr("acorn.eval.decoder_probe.load_day_split", _boom)
    monkeypatch.chdir(tmp_path)  # a checkpoint written anywhere relative would land here
    model = _FakeEncoderModel()
    bundles = {
        "s": {
            "train_x": torch.randn(64, 8),
            "train_y": torch.randn(64, 2),
            "test_x": torch.randn(32, 8),
            "test_y": torch.randn(32, 2),
            "n_labels": 2,
            "num_days": 1,
            "dataset_name": "fake",
            "use_smooth": True,
            "xds_smooth": False,
            "showcase_unseen_day": 0,
        }
    }
    metrics = evaluate_embedding_decoders(
        model,
        loader=None,
        bundles=bundles,
        device=torch.device("cpu"),
        n_decoder_steps=2,
        seed=0,
        decoder_val_checkpoint=True,
        decoder_cls=BaseGRUDecoder,
        decoder_kwargs=_SMALL,
        embedding_dim=8,
        window_size=32,
    )
    assert "r2_seen_test" in metrics["s"]
    assert metrics["s"]["r2_unseen"] == {}
    decoder = model._decoders["s"]
    assert decoder.window_size == 32
    assert decoder.best_epoch_ >= 1
    assert not list(tmp_path.iterdir())  # no checkpoint file


def test_probe_mlp_does_not_take_gru_kwargs():
    from acorn.models.decoder_mlp import TwoLayerMLP

    # the MLP probe takes its step count from max_iters (default 10000), not from n_steps
    dec = _fit(
        _FakeEncoderModel(),
        32,
        window_size=64,
        mlp_decoder=True,
        decoder_kwargs={"max_iters": 3},
    )
    assert isinstance(dec, TwoLayerMLP)
    assert not hasattr(dec, "window_size")
    assert dec.best_epoch_ == 3


@pytest.mark.parametrize("adv", ["oneshot", "pgd"])
def test_probe_decoder_adv_halves_steps(adv):
    from acorn.models.decoder_adversarial import AdversarialGRUDecoder
    from acorn.models.decoder_random_noise import RandomNoiseGRUDecoder

    expected_cls = {"oneshot": RandomNoiseGRUDecoder, "pgd": AdversarialGRUDecoder}[adv]
    dec = _fit(_FakeEncoderModel(), 48, decoder_adv=adv)
    assert isinstance(dec, expected_cls)
    assert dec.best_epoch_ == 2  # n_steps=4, halved because every step trains two passes


def test_decoder_keep_best_uses_train_as_val_and_restores():
    dec = BaseGRUDecoder(embedding_dim=8, hidden=16, n_labels=2, window_size=8)
    out = dec.fit(torch.randn(40, 8), torch.randn(40, 2), seed=0, keep_best=True, n_train_steps=4)
    assert out is dec
    assert 1 <= dec.best_epoch_ <= 4
    assert math.isfinite(dec.best_val_r2_)

    probed = _fit(_FakeEncoderModel(), 40, keep_best=True, window_size=8)
    assert 1 <= probed.best_epoch_ <= 4
    assert math.isfinite(probed.best_val_r2_)
