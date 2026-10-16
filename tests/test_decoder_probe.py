"""CPU smoke tests for post-hoc embedding decoder probes."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from acorn.eval.decoder_probe import (
    DECODER_KNOBS,
    decoder_overrides,
    encode_full_trajectory,
    evaluate_embedding_decoders,
    train_session_decoder,
)
from acorn.models.decoder_adversarial import AdversarialGRUDecoder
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
    knobs = {k: kwargs.pop(k) for k in list(kwargs) if k in DECODER_KNOBS}
    options.update(kwargs)
    options["decoder_kwargs"] = {**options["decoder_kwargs"], **decoder_overrides(knobs)}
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


def test_pgd_decoder_shared_validation_fit_is_explicit_opt_in(monkeypatch):
    calls = []

    def _shared_fit(self, *_args, **kwargs):
        calls.append((self.val_schedule, kwargs["n_train_steps"], kwargs["use_val_checkpoint"]))
        return self

    monkeypatch.setattr(BaseGRUDecoder, "fit", _shared_fit)
    dec = _fit(
        _FakeEncoderModel(),
        32,
        n_steps=10,
        use_val_checkpoint=True,
        decoder_adv="pgd",
        decoder_adv_val_schedule=True,
    )
    assert isinstance(dec, AdversarialGRUDecoder)
    assert calls == [(True, 10, True)]
    assert _fit(_FakeEncoderModel(), 32, decoder_adv="pgd").val_schedule is False


def test_decoder_validation_every_epoch_can_select_interior_epoch(monkeypatch):
    calls = 0

    def _score(self, *_args, **_kwargs):
        nonlocal calls
        calls += 1
        return 0.01 * calls if calls <= 17 else 0.17 - 0.001 * (calls - 17)

    monkeypatch.setattr(BaseGRUDecoder, "_train_window_step", lambda self, *_a, **_k: None)
    monkeypatch.setattr(BaseGRUDecoder, "score", _score)
    monkeypatch.setattr(BaseGRUDecoder, "_fit_fixed_steps", lambda *_a, **_k: None)
    dec = _fit(
        _FakeEncoderModel(),
        160,
        n_steps=120,
        use_val_checkpoint=True,
        decoder_kwargs={**_SMALL, "kb_score_every": 50},
        decoder_val_every=1,
        decoder_min_epochs=200,
        decoder_patience=200,
        decoder_amp_enabled=False,
        decoder_score_window_batch_size=1,
        window_size=8,
    )
    assert calls == 120
    assert dec.kb_score_every == 1
    assert dec.best_epoch_ == 17
    assert (dec.min_epochs, dec.patience) == (200, 200)
    assert dec.amp_enabled is False
    assert dec.score_window_batch_size == 1


def test_decoder_knobs_default_to_the_constructor_values():
    dec = _fit(
        _FakeEncoderModel(),
        32,
        n_steps=1,
        decoder_kwargs={**_SMALL, "kb_score_every": 7, "min_epochs": 11, "patience": 5},
    )
    assert (dec.kb_score_every, dec.min_epochs, dec.patience) == (7, 11, 5)
    assert dec.amp_enabled is True
    assert dec.score_window_batch_size is None
    assert dec.force_packing is False
    assert dec.random_l2_noise is False


def test_decoder_can_disable_amp_inside_an_outer_cpu_autocast(monkeypatch):
    seen = []
    original_forward = BaseGRUDecoder.forward

    def _observe(self, embs, lengths=None):
        out = original_forward(self, embs, lengths)
        seen.append((torch.is_autocast_enabled("cpu"), embs.dtype, out.dtype))
        return out

    monkeypatch.setattr(BaseGRUDecoder, "forward", _observe)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _fit(_FakeEncoderModel(), 32, n_steps=1, decoder_amp_enabled=False)
    assert seen
    assert all(not ac and i == torch.float32 and o == torch.float32 for ac, i, o in seen)


def test_single_window_scoring_preserves_order_and_r2():
    torch.manual_seed(11)
    kwargs = {"embedding_dim": 8, "hidden": 8, "n_labels": 2, "window_size": 4}
    batched = BaseGRUDecoder(**kwargs, amp_enabled=False)
    single = BaseGRUDecoder(**kwargs, amp_enabled=False, score_window_batch_size=1)
    single.load_state_dict(batched.state_dict())
    x, y = torch.randn(17, 8), torch.randn(17, 2)
    seen = []
    original_forward = single.forward

    def _observe(embs, lengths=None):
        seen.append(embs.detach().clone())
        return original_forward(embs, lengths)

    single.forward = _observe
    expected = torch.stack([x[start : start + 4] for start in (0, 4, 8, 12)])
    score_batched = batched.score(x, y, torch.device("cpu"))
    score_single = single.score(x, y, torch.device("cpu"))
    assert len(seen) == 4 and all(chunk.shape[0] == 1 for chunk in seen)
    assert torch.equal(torch.cat(seen, dim=0), expected)
    assert math.isclose(score_single, score_batched, rel_tol=1e-6, abs_tol=1e-6)


def test_force_packing_packs_full_windows_when_scoring():
    torch.manual_seed(7)
    kwargs = {
        "embedding_dim": 8,
        "hidden": 8,
        "n_labels": 2,
        "window_size": 4,
        "amp_enabled": False,
    }
    dense = BaseGRUDecoder(**kwargs)
    packed = BaseGRUDecoder(**kwargs, force_packing=True, score_window_batch_size=1)
    packed.load_state_dict(dense.state_dict())
    x, y = torch.randn(17, 8), torch.randn(17, 2)
    lengths_seen = []
    packed_forward = packed.forward

    def _record(embs, lengths=None):
        lengths_seen.append(lengths)
        return packed_forward(embs, lengths)

    packed.forward = _record
    dense_score = dense.score(x, y, torch.device("cpu"))
    packed_score = packed.score(x, y, torch.device("cpu"))
    assert len(lengths_seen) == 4
    assert all(torch.equal(n, torch.full((1,), 4)) for n in lengths_seen)
    assert math.isclose(packed_score, dense_score, rel_tol=1e-5, abs_tol=1e-5)


def test_pgd_probe_propagates_global_geometry_and_adversarial_clip(monkeypatch):
    import acorn.models.decoder_adversarial as adversarial

    styles, clip_limits = [], []
    original_init = adversarial.init_adv_noise
    original_clip = torch.nn.utils.clip_grad_norm_

    def _observe_init(x, eps, style, device):
        styles.append(style)
        out = original_init(x, eps, style, device)
        assert torch.all((out - x).flatten(1).norm(dim=1) <= eps + 1e-6)
        return out

    def _observe_clip(parameters, max_norm, *args, **kwargs):
        clip_limits.append(max_norm)
        return original_clip(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(adversarial, "init_adv_noise", _observe_init)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _observe_clip)
    dec = _fit(
        _FakeEncoderModel(),
        64,
        n_steps=2,
        seed=3,
        decoder_adv="pgd",
        decoder_adv_style="global",
        decoder_adv_final_grad_clip=1.0,
        decoder_force_packing=True,
        decoder_kwargs={**_SMALL, "adv_steps": 1},
    )
    assert isinstance(dec, AdversarialGRUDecoder)
    assert (dec.adv_style, dec.final_adv_grad_clip, dec.force_packing) == ("global", 1.0, True)
    assert styles == ["global"]
    assert clip_limits == [1.0, 1.0]


def test_pgd_decoder_accepts_the_legacy_bin_style_and_rejects_others():
    assert AdversarialGRUDecoder(embedding_dim=8, adv_style="bin").adv_style == "channel"
    with pytest.raises(ValueError):
        AdversarialGRUDecoder(embedding_dim=8, adv_style="time_bin")


def test_random_l2_decoder_step_adds_one_global_noise_draw(monkeypatch):
    dec = BaseGRUDecoder(
        embedding_dim=3, hidden=4, layers=1, n_labels=2, batch_size=2, window_size=4,
        random_l2_noise=True,
    )  # fmt: skip
    x_batch, y_batch = torch.randn(2, 4, 3), torch.randn(2, 4, 2)
    lengths = torch.full((2,), 4, dtype=torch.long)
    monkeypatch.setattr(
        "acorn.models.decoder_base.sample_embedding_windows",
        lambda *_a, **_k: (x_batch, y_batch, lengths),
    )
    seen = []
    raw_forward = dec.forward

    def _capture(embs, seq_lengths=None):
        seen.append(embs.detach().clone())
        return raw_forward(embs, seq_lengths)

    dec.forward = _capture
    optimizer = torch.optim.SGD(dec.parameters(), lr=0.01)
    dec._train_window_step(
        torch.randn(8, 3), torch.randn(8, 2), 4, torch.device("cpu"), optimizer, nn.MSELoss()
    )
    assert len(seen) == 1
    delta = seen[0] - x_batch
    assert torch.allclose(delta.flatten(1).norm(p=2, dim=1), torch.full((2,), 0.1), atol=1e-6)


def test_probe_random_l2_flag_reaches_base_decoder():
    dec = _fit(_FakeEncoderModel(), 24, n_steps=1, random_l2_noise=True)
    assert dec.random_l2_noise is True


def test_decoder_keep_best_uses_train_as_val_and_restores():
    dec = BaseGRUDecoder(embedding_dim=8, hidden=16, n_labels=2, window_size=8)
    out = dec.fit(torch.randn(40, 8), torch.randn(40, 2), seed=0, keep_best=True, n_train_steps=4)
    assert out is dec
    assert 1 <= dec.best_epoch_ <= 4
    assert math.isfinite(dec.best_val_r2_)

    probed = _fit(_FakeEncoderModel(), 40, keep_best=True, window_size=8)
    assert 1 <= probed.best_epoch_ <= 4
    assert math.isfinite(probed.best_val_r2_)
