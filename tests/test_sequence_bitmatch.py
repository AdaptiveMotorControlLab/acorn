"""Tier A / Tier B bit-match tests (tiny CPU fixtures)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from acorn.models.sequence.multi_task_model import SequenceMultiTaskModel
from acorn.models.sequence.unfolder import Unfolder
from acorn.train.adversarial import init_adv_noise
from acorn.train.config import AdvConfig
from acorn.train.sequence.adversarial_ctc import l2_adv_ctc
from acorn.train.sequence.config import SequenceTrainConfig
from acorn.train.sequence.ctc_trainer import ADAM_EPS, WEIGHT_DECAY, CtcTrainer
from acorn.train.sequence.get_batch import get_batch
from tests._helpers import copy_dropoutv2_into_multi
from tests.reference_offset36_ctc import reference_clean_and_pgd_step, reference_get_batch


def test_single_dataset_trunk_matches_offset36_dropoutv2():
    from acorn._vendor import cebra

    torch.manual_seed(0)
    kernel, stride = 4, 2
    f, t = 6, 40
    hidden_dim, embedding_dim = 16, 8
    in_ch = f * kernel
    v2 = cebra.models.Offset36Dropoutv2(in_ch, hidden_dim, embedding_dim)
    model = SequenceMultiTaskModel(
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        kernel=kernel,
        stride=stride,
        hidden=8,
        layers=1,
        dropout=0.0,
    )
    model.add_session("nlp21", f, "nlp", use_smooth=False)
    copy_dropoutv2_into_multi(v2, model.encoder.cebra, "nlp21")
    model.eval()
    v2.eval()
    x = torch.randn(2, t, f)
    lengths = torch.tensor([t, t], dtype=torch.long)
    with torch.no_grad():
        embs, _ = model.encode(x, lengths, "nlp21")
        unfolded, _ = Unfolder(kernel, stride)(x, lengths)
        x_c = unfolded.permute(0, 2, 1)
        x_c = F.pad(x_c, (18, 17), mode="replicate")
        ref = v2(x_c)
        if ref.dim() == 2:
            ref = ref.unsqueeze(-1)
        ref = ref.permute(0, 2, 1)
    assert embs.shape == ref.shape
    assert torch.allclose(embs, ref, atol=1e-5, rtol=1e-5)


def test_get_batch_matches_frozen_reference():
    torch.manual_seed(0)
    x = torch.randn(3, 20, 8)
    x_len = torch.tensor([20, 18, 16])
    torch.manual_seed(1)
    got = get_batch(x, x_len, batch_size=7, offset=2)
    torch.manual_seed(1)
    ref = reference_get_batch(x, x_len, 7, 2)
    assert len(got) == len(ref)
    for a, b in zip(got, ref, strict=True):
        assert torch.equal(a, b)


def _tiny_ctc_model():
    model = SequenceMultiTaskModel(
        hidden_dim=16, embedding_dim=8, kernel=4, stride=2, hidden=8, layers=1, dropout=0.0
    )
    model.add_session("nlp21", 6, "nlp", use_smooth=False)
    model.add_task_head("nlp", 5)
    return model


def test_clean_and_pgd_step_matches_frozen_reference():
    """Tier B(2): numeric parity of one clean step + l2 PGD vs frozen trainer.py port."""
    from acorn._vendor import cebra

    torch.manual_seed(7)
    device = torch.device("cpu")
    prod = _tiny_ctc_model()
    ref_model = _tiny_ctc_model()
    ref_model.load_state_dict(prod.state_dict())
    prod.train()
    ref_model.train()

    x = torch.randn(2, 40, 6)
    x_len = torch.tensor([40, 36], dtype=torch.long)
    y = torch.tensor([[1, 2, 3, 0], [2, 1, 0, 0]], dtype=torch.long)
    y_len = torch.tensor([3, 2], dtype=torch.long)
    ctc_criterion = torch.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    infonce = cebra.models.FixedCosineInfoNCE(0.4).to(device)
    opt_kwargs = {
        "lr": 0.02,
        "betas": (0.9, 0.999),
        "eps": ADAM_EPS,
        "weight_decay": WEIGHT_DECAY,
    }
    opt_prod = torch.optim.Adam(prod.parameters(), **opt_kwargs)
    opt_ref = torch.optim.Adam(ref_model.parameters(), **opt_kwargs)
    cfg = SequenceTrainConfig(
        dataset_keys=["nlp21"],
        n_batch=1,
        batch_size=2,
        kernel=4,
        stride=2,
        hidden=8,
        layers=1,
        dropout=0.0,
        hidden_dim=16,
        embedding_dim=8,
        offset=2,
        cont_batch=8,
        temperature=0.4,
        adv=AdvConfig(enabled=True, eps=0.8, steps=2),
    )
    trainer = CtcTrainer(prod, {}, device, cfg)

    torch.manual_seed(11)
    loss_clean, _ctc, _nce, triples = trainer._clean_step(
        x, y, x_len, y_len, "nlp21", opt_prod, ctc_criterion, infonce
    )
    loss_adv, x_adv = l2_adv_ctc(
        prod,
        opt_prod,
        x,
        y,
        x_len,
        y_len,
        "nlp21",
        ctc_criterion,
        infonce,
        triples,
        adv_eps=0.8,
        adv_steps=2,
        alpha=None,
    )

    torch.manual_seed(11)
    ref_clean, ref_x_adv, ref_adv = reference_clean_and_pgd_step(
        ref_model,
        opt_ref,
        x,
        y,
        x_len,
        y_len,
        "nlp21",
        ctc_criterion,
        infonce,
        cont_batch=8,
        offset=2,
        adv_eps=0.8,
        adv_steps=2,
        alpha=None,
    )
    assert torch.allclose(loss_clean, ref_clean, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_adv, ref_x_adv, atol=1e-5, rtol=1e-5)
    assert torch.allclose(loss_adv, ref_adv, atol=1e-5, rtol=1e-5)
    for p_a, p_b in zip(prod.parameters(), ref_model.parameters(), strict=True):
        assert torch.allclose(p_a, p_b, atol=1e-5, rtol=1e-5)


def test_ctc_gru_is_bidirectional():
    model = _tiny_ctc_model()
    gru = model.session_decoder("nlp21").gru
    assert gru.bidirectional is True
    assert model.bidir is True


def test_l2_adv_ctc_gaussian_skips_the_pgd_inner_loop():
    from acorn._vendor import cebra

    torch.manual_seed(3)
    device = torch.device("cpu")
    model = _tiny_ctc_model()
    model.train()
    x = torch.randn(2, 40, 6)
    x_len = torch.tensor([40, 36], dtype=torch.long)
    y = torch.tensor([[1, 2, 3, 0], [2, 1, 0, 0]], dtype=torch.long)
    y_len = torch.tensor([3, 2], dtype=torch.long)
    ctc_criterion = torch.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    infonce = cebra.models.FixedCosineInfoNCE(0.4).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    with torch.no_grad():
        model(x, x_len, "nlp21")
        embeddings, emb_lengths = model.get_cebra_embs()
    triples = get_batch(embeddings, emb_lengths, 8, 2)[3:]
    torch.manual_seed(9)
    expect = init_adv_noise(x, 0.8, "gaussian", device)
    torch.manual_seed(9)
    _loss, x_adv = l2_adv_ctc(
        model,
        opt,
        x,
        y,
        x_len,
        y_len,
        "nlp21",
        ctc_criterion,
        infonce,
        triples,
        adv_eps=0.8,
        adv_steps=10,
        adv_style="gaussian",
    )
    assert torch.allclose(x_adv, expect, atol=1e-5, rtol=1e-5)


def test_l2_adv_ctc_rejects_other_geometries():
    import pytest

    with pytest.raises(ValueError, match="'channel' or 'gaussian'"):
        l2_adv_ctc(
            *([None] * 2),
            torch.zeros(1),
            *([None] * 3),
            "nlp21",
            None,
            None,
            None,
            adv_eps=0.8,
            adv_steps=10,
            adv_style="time_bin",
        )


def test_ctc_trainer_forwards_the_attack_style(monkeypatch):
    from acorn.train.sequence import ctc_trainer

    seen = {}

    def _spy(*args, **kwargs):
        seen["adv_style"] = kwargs["adv_style"]
        return torch.zeros(()), torch.zeros(1)

    monkeypatch.setattr(ctc_trainer, "l2_adv_ctc", _spy)
    cfg = SequenceTrainConfig(
        dataset_keys=["nlp21"], n_batch=1, adv=AdvConfig(enabled=True, style="gaussian")
    )
    trainer = ctc_trainer.CtcTrainer(object(), {}, torch.device("cpu"), cfg)
    trainer._adversarial_step(None, None, None, None, "nlp21", None, None, None, None)
    assert seen["adv_style"] == "gaussian"


def _run_selection_trainer(monkeypatch, cers, **config_kwargs):
    from types import SimpleNamespace

    from acorn.train.sequence import ctc_trainer

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))

    batch = (
        torch.zeros(1, 2, 1),
        torch.ones(1, 1, dtype=torch.long),
        torch.tensor([2]),
        torch.tensor([1]),
    )
    monkeypatch.setattr(ctc_trainer, "TrialDataset", lambda split: split)
    monkeypatch.setattr(ctc_trainer, "DataLoader", lambda *args, **kwargs: [batch])
    monkeypatch.setattr(ctc_trainer, "_contrastive_criterion", lambda *args: object())

    def _clean_step(self, *args):
        with torch.no_grad():
            self.model.weight.add_(1.0)
        args[5].step()
        zero = torch.tensor(0.0)
        return zero, zero, zero, None

    monkeypatch.setattr(ctc_trainer.CtcTrainer, "_clean_step", _clean_step)
    monkeypatch.setattr(ctc_trainer.CtcTrainer, "_adversarial_step", lambda *args: None)
    values = iter(cers)
    monkeypatch.setattr(ctc_trainer, "evaluate_split", lambda *a, **k: {"cer": next(values)})
    session = SimpleNamespace(train=object(), validation=object(), blank_index=0)
    model = _Model()
    config = SequenceTrainConfig(dataset_keys=["nlp21"], batch_size=1, **config_kwargs)
    metrics = CtcTrainer(model, {"nlp21": session}, torch.device("cpu"), config).run()
    return model, metrics


def test_checkpoint_selection_restores_the_requested_validation_state(monkeypatch):
    model, metrics = _run_selection_trainer(
        monkeypatch, [0.5, 0.1, 0.3], n_batch=5, validation_every=2
    )
    assert metrics["checkpoint_selection"] == "best"
    assert metrics["selected_checkpoint_step"] == 2
    assert model.weight.item() == 3.0

    model, metrics = _run_selection_trainer(
        monkeypatch,
        [0.5, 0.1, 0.3],
        n_batch=5,
        validation_every=2,
        checkpoint_selection="last_periodic",
    )
    assert metrics["checkpoint_selection"] == "last_periodic"
    assert metrics["selected_checkpoint_step"] == 4
    assert model.weight.item() == 5.0


def test_last_periodic_selection_keeps_the_state_when_cer_is_nonfinite(monkeypatch):
    model, metrics = _run_selection_trainer(
        monkeypatch,
        [float("nan")] * 2,
        n_batch=2,
        validation_every=1,
        checkpoint_selection="last_periodic",
    )
    assert metrics["selected_checkpoint_step"] == 1
    assert torch.isnan(torch.tensor(metrics["best_cer"]))
    assert model.weight.item() == 2.0
