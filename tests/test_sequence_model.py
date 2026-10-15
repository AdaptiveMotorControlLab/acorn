"""Sequence-format unit tests: Unfolder, CTC head, task-keyed model, collate."""

from __future__ import annotations

import torch

from acorn.models.multi_session import MultiSessionModel
from acorn.models.sequence.interfaces import SequenceEncoderModel
from acorn.models.sequence.multi_task_model import SequenceMultiTaskModel
from acorn.models.sequence.task_head import CtcTaskHead
from acorn.models.sequence.unfolder import Unfolder
from acorn.train.sequence.adversarial_ctc import ctc_adv_alpha
from tests.reference_offset36_ctc import (
    reference_ctc_adv_alpha,
    reference_unfold_ctc_length,
    reference_unfold_tensor_length,
)


def test_unfolder_tensor_and_length_formulas_differ():
    kernel, stride, t = 32, 4, 40
    x = torch.randn(2, t, 6)
    lengths = torch.tensor([t, t], dtype=torch.long)
    out, out_len = Unfolder(kernel, stride)(x, lengths)
    tensor_t = reference_unfold_tensor_length(t, kernel, stride)
    ctc_t = reference_unfold_ctc_length(t, kernel, stride)
    assert tensor_t == 3
    assert ctc_t == 2
    assert tensor_t == ctc_t + 1
    assert out.shape == (2, tensor_t, 6 * kernel)
    assert out_len.tolist() == [ctc_t, ctc_t]


def test_ctc_head_does_not_pack_and_has_right_width():
    head = CtcTaskHead(num_classes=5, embedding_dim=8, hidden=16, layers=1, dropout=0.0, bidir=True)
    embs = torch.randn(2, 7, 8)
    logits = head(embs, lengths=torch.tensor([7, 5]))
    assert logits.shape == (2, 7, 5)


def test_sequence_model_shares_one_task_head_and_one_trunk_across_sessions():
    model = SequenceMultiTaskModel(
        hidden_dim=16, embedding_dim=8, kernel=4, stride=2, hidden=8, layers=1, dropout=0.0
    )
    sessions = (
        ("speech24", "speech", 5, 5),
        ("nlp10", "nlp", 4, 6),
        ("nlp21", "nlp", 4, 7),
        ("speech45", "speech", 5, 8),
    )  # (key, task, n_classes, n_features)
    for key, task, n_cls, n_feat in sessions:
        model.add_session(key, n_feat, task, use_smooth=False)
        model.add_task_head(task, n_cls)
    assert isinstance(model, SequenceEncoderModel)
    assert model.session_decoder("speech24") is model.session_decoder("speech45")
    assert model.session_decoder("nlp10") is model.session_decoder("nlp21")
    assert model.session_decoder("speech24") is not model.session_decoder("nlp10")
    assert model.session_keys == ["speech24", "nlp10", "nlp21", "speech45"]
    shared_trunk = model.encoder.cebra.first_net
    for key, _task, _n_cls, n_feat in sessions:
        conv = model.encoder.cebra.session_layer.session_dict[model._safe_key(key)]
        assert conv.in_channels == n_feat * 4  # per-session input layer, kernel 4
        assert model.encoder.cebra.first_net is shared_trunk

    x = torch.randn(2, 40, 5)
    lengths = torch.tensor([40, 40], dtype=torch.long)
    logits, out_len = model(x, lengths, "speech24")
    assert logits.shape[0] == 2
    assert logits.shape[-1] == 5
    assert out_len.dtype == torch.int32


def test_task_key_default_preserves_one_to_one():
    model = MultiSessionModel(hidden_dim=16, embedding_dim=4)
    model.add_session("iw_j", num_neurons=8, n_labels=2, use_smooth=False)
    model.add_session("pg_p", num_neurons=8, n_labels=2, use_smooth=False)

    class _Dec(torch.nn.Module):
        def forward(self, embs, lengths=None):
            return embs

    d1, d2 = _Dec(), _Dec()
    model.set_session_decoder("iw_j", d1)
    model.set_session_decoder("pg_p", d2)
    assert model.session_decoder("iw_j") is d1
    assert model.session_decoder("pg_p") is d2


def test_shared_task_key_returns_same_head():
    model = MultiSessionModel(hidden_dim=16, embedding_dim=4)
    model.add_session("a", num_neurons=8, n_labels=2, use_smooth=False, task_key="t")
    model.add_session("b", num_neurons=8, n_labels=2, use_smooth=False, task_key="t")

    class _Dec(torch.nn.Module):
        def forward(self, embs, lengths=None):
            return embs

    dec = _Dec()
    model.set_session_decoder("a", dec)
    assert model.session_decoder("b") is dec


def test_ctc_adv_alpha_is_eps_over_five_not_two_eps_over_steps():
    assert ctc_adv_alpha(0.8) == reference_ctc_adv_alpha(0.8)
    assert ctc_adv_alpha(0.8) == 0.16
    from acorn.train.adversarial import default_adv_alpha

    assert default_adv_alpha(0.8, 5, "channel") != ctc_adv_alpha(0.8)
