"""Tiny CPU bit-match tests for time-bin Offset36MultiEncoder vs the frozen reference."""

from __future__ import annotations

import torch
import torch.nn as nn

from acorn.models.encoder import AcornEncoder
from acorn.models.offset36_multi import Offset36MultiEncoder
from acorn.train.encoder_trainer import EncoderTrainer
from acorn.utils.l2_attack import fixed_radius_l2_noise
from tests._helpers import copy_dropoutv2_into_multi
from tests.reference_offset36_gru import Offset36MultiEncoder as FrozenOffset36MultiEncoder
from tests.reference_offset36_gru import reference_build_encoder_optimizer


def _tiny_offset36_pair(session: str = "sess", n_neurons: int = 6, hidden: int = 16, out: int = 8):
    ref = FrozenOffset36MultiEncoder(hidden, out)
    prod = Offset36MultiEncoder(hidden, out)
    ref.add_session(session, n_neurons, use_smooth=False)
    prod.add_session(session, n_neurons, use_smooth=False)
    prod.load_state_dict(ref.state_dict())
    return ref, prod


def test_acorn_offset36_multi_matches_the_frozen_reference_forward():
    torch.manual_seed(0)
    session = "sess"
    ref, prod = _tiny_offset36_pair(session)
    ref.eval()
    prod.eval()
    x = torch.randn(2, 6, 40)
    with torch.no_grad():
        y_ref = ref(x, session)
        y_prod = prod(x, session)
    assert y_prod.shape == y_ref.shape
    assert torch.allclose(y_prod, y_ref, atol=1e-5, rtol=1e-5)


def test_timebin_single_dataset_trunk_matches_offset36_dropoutv2():
    from acorn._vendor import cebra

    torch.manual_seed(0)
    n_neurons, hidden_dim, embedding_dim = 6, 16, 8
    session_key = "s0"
    v2 = cebra.models.Offset36Dropoutv2(n_neurons, hidden_dim, embedding_dim)
    multi = Offset36MultiEncoder(hidden_dim, embedding_dim)
    sk = AcornEncoder._safe_key(session_key)
    multi.add_session(sk, n_neurons, use_smooth=False)
    copy_dropoutv2_into_multi(v2, multi, session_key)
    multi.eval()
    v2.eval()
    x = torch.randn(2, n_neurons, 36)
    with torch.no_grad():
        got = multi(x, sk)
        ref = v2(x)
        if ref.dim() == 2:
            ref = ref.unsqueeze(-1)
        if got.dim() == 2:
            got = got.unsqueeze(-1)
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_offset36_gru_one_adamw_step_matches_the_frozen_reference():
    torch.manual_seed(0)
    session = "sess"
    ref, prod = _tiny_offset36_pair(session)
    ref.eval()
    prod.eval()
    x = torch.randn(2, 6, 36)
    args = {"enc_lr": 3e-5, "nBatch": 1}
    prod_opt = EncoderTrainer(None, {}, torch.device("cpu"), args).build_optimizer(
        list(prod.parameters())
    )
    assert EncoderTrainer(None, {}, torch.device("cpu"), args).build_scheduler(prod_opt, 1) is None
    ref_opt, ref_sched = reference_build_encoder_optimizer(
        list(ref.parameters()),
        {
            "enc_optimizer": "adamw",
            "enc_lr": 3e-5,
            "enc_weight_decay": 0.01,
            "nBatch": 1,
        },
    )
    assert ref_sched is None
    assert isinstance(prod_opt, torch.optim.AdamW)
    assert isinstance(ref_opt, torch.optim.AdamW)

    prod.zero_grad(set_to_none=True)
    ref.zero_grad(set_to_none=True)
    prod(x, session).pow(2).mean().backward()
    ref(x, session).pow(2).mean().backward()
    prod_opt.step()
    ref_opt.step()
    for p_a, p_b in zip(prod.parameters(), ref.parameters(), strict=True):
        assert torch.allclose(p_a, p_b, atol=1e-5, rtol=1e-5)


class _Batch:
    def __init__(self):
        self.reference = torch.zeros(2, 3, 5)
        self.positive = torch.ones(2, 3, 5)
        self.negative = torch.full((2, 3, 5), 2.0)

    def to(self, device):
        return self


class _TinyEncoderModel(nn.Module):
    """Just enough of the multi-session container for EncoderTrainer.run."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.encoder = nn.Identity()
        self.inputs = []

    def encoder_parameters(self):
        return [self.scale]

    def freeze_decoder(self):
        pass

    def unfreeze_encoder(self):
        pass

    def encoder_train(self, _mode):
        pass

    def decoder_train(self, _mode):
        pass

    def get_offset(self):
        return None

    def encode_windows(self, x, _session):
        self.inputs.append(x.detach().clone())
        return self.scale * x.mean(dim=(1, 2))


def _patch_trainer(monkeypatch, batches, optimizer=None):
    import acorn.train.encoder_trainer as trainer_module

    monkeypatch.setattr(
        trainer_module,
        "_contrastive_criterion",
        lambda *_a: lambda r, p, n: ((r + p + n).square().mean(), None, None),
    )
    monkeypatch.setattr(trainer_module, "build_cebra_train_dataset", lambda *_a: object())
    monkeypatch.setattr(trainer_module, "build_cebra_loader", lambda *_a, **_k: batches)
    monkeypatch.setattr(
        EncoderTrainer,
        "build_optimizer",
        lambda _self, params: optimizer or torch.optim.SGD(params, lr=0.01),
    )
    monkeypatch.setattr(EncoderTrainer, "build_scheduler", lambda *_a: None)
    return trainer_module


_TINY_BUNDLES = {"s": {"train_x": torch.zeros(16, 3), "train_y": torch.zeros(16, 1)}}


def test_random_l2_encoder_noises_only_the_reference_in_one_update(monkeypatch):
    class CountingOptimizer:
        def __init__(self, params):
            self.inner = torch.optim.SGD(params, lr=0.01)
            self.steps = 0

        def zero_grad(self, **kwargs):
            self.inner.zero_grad(**kwargs)

        def step(self):
            self.steps += 1
            self.inner.step()

    batch, model = _Batch(), _TinyEncoderModel()
    optimizer = CountingOptimizer(model.encoder_parameters())
    _patch_trainer(monkeypatch, [batch], optimizer)
    torch.manual_seed(31)
    expected_delta = fixed_radius_l2_noise(batch.reference, 0.5, "channel")
    torch.manual_seed(31)
    result = EncoderTrainer(
        model,
        _TINY_BUNDLES,
        torch.device("cpu"),
        {
            "nBatch": 1,
            "batchSize": 2,
            "adv": False,
            "random_l2_noise": True,
            "adv_eps": 0.5,
            "adv_style": "channel",
            "encoder_val_checkpoint": False,
        },
    ).run()
    assert optimizer.steps == 1
    assert len(model.inputs) == 3
    assert torch.allclose(model.inputs[0] - batch.reference, expected_delta)
    assert torch.equal(model.inputs[1], batch.positive)
    assert torch.equal(model.inputs[2], batch.negative)
    assert result["random_l2_noise_eps"] == {"s": 0.5}
    assert result["random_l2_noise_style"] == "channel"


def test_encoder_validation_every_step_can_select_an_interior_checkpoint(monkeypatch):
    trainer_module = _patch_trainer(monkeypatch, [_Batch() for _ in range(4)])
    scores = iter([5.0, 1.0, 4.0, 3.0])
    evals = 0

    def _eval(*_args, **_kwargs):
        nonlocal evals
        evals += 1
        return next(scores)

    monkeypatch.setattr(trainer_module, "_eval_encoder_val_loss", _eval)
    result = EncoderTrainer(
        _TinyEncoderModel(),
        _TINY_BUNDLES,
        torch.device("cpu"),
        {
            "nBatch": 4,
            "batchSize": 2,
            "adv": False,
            "encoder_val_checkpoint": True,
            "encoder_val_every": 1,
            "encoder_min_epochs": 0,
            "encoder_patience": 100,
        },
    ).run()
    assert evals == 4
    assert result["encoder_best_step"] == 2
    assert (result["encoder_val_every"], result["encoder_min_epochs"]) == (1, 0)
    assert result["encoder_patience"] == 100


def test_encoder_metrics_omit_the_validation_schedule_at_defaults(monkeypatch):
    _patch_trainer(monkeypatch, [_Batch()])
    result = EncoderTrainer(
        _TinyEncoderModel(),
        _TINY_BUNDLES,
        torch.device("cpu"),
        {"nBatch": 1, "batchSize": 2, "adv": False, "encoder_val_checkpoint": False},
    ).run()
    assert "encoder_val_every" not in result
    assert "random_l2_noise_eps" not in result
