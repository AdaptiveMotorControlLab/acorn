"""The test-time l2 attack: parity with the frozen reference, and the perturbation budget."""

from __future__ import annotations

import torch
import torch.nn as nn

from acorn.eval.adv import l2_attack_eval
from tests.reference_acorn_adv import reference_l2_attack_eval


class _IdEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def transform(self, x, session):
        return x + self.bias * 0.0


class _IdDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))
        self.gru = None

    def forward_window(self, predictions, y, device):
        return predictions, y


def test_l2_attack_eval_matches_the_frozen_reference():
    torch.manual_seed(0)
    x = torch.randn(4, 3)
    y = torch.randn(4, 3)
    prod_enc = _IdEnc()
    prod_dec = _IdDec()
    ref_enc = _IdEnc()
    ref_dec = _IdDec()
    ref_enc.load_state_dict(prod_enc.state_dict())
    ref_dec.load_state_dict(prod_dec.state_dict())
    device = torch.device("cpu")
    got = l2_attack_eval(
        x.clone(),
        y.clone(),
        prod_enc,
        prod_dec,
        "s",
        epsilon=0.2,
        num_steps=3,
        device=device,
    )
    expect = reference_l2_attack_eval(
        x.clone(),
        y.clone(),
        ref_enc,
        ref_dec,
        "s",
        epsilon=0.2,
        num_steps=3,
        device=device,
    )
    torch.testing.assert_close(got, expect)
    assert not torch.allclose(got, x)
    assert not got.requires_grad


def test_l2_attack_eval_stays_inside_the_epsilon_ball():
    torch.manual_seed(1)
    x = torch.randn(5, 3)
    y = torch.randn(5, 3)
    epsilon = 0.3
    got = l2_attack_eval(
        x.clone(),
        y,
        _IdEnc(),
        _IdDec(),
        "s",
        epsilon=epsilon,
        num_steps=4,
        device=torch.device("cpu"),
    )
    radii = (got - x).norm(dim=1)
    assert float(radii.max()) <= epsilon + 1e-5
    assert float(radii.max()) > 0


def test_l2_attack_eval_with_zero_epsilon_returns_the_input():
    x = torch.randn(4, 3)
    out = l2_attack_eval(
        x.clone(),
        torch.randn(4, 3),
        _IdEnc(),
        _IdDec(),
        "s",
        epsilon=0.0,
        device=torch.device("cpu"),
    )
    torch.testing.assert_close(out, x)
