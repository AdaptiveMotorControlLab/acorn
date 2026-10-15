"""PGD perturbations stay inside their l2 budget, with the geometry each style promises.

Windows have shape (batch, neurons, time):

* ``channel``: one ball per neuron, norm over time.
* ``time_bin``: one ball per time bin, norm over neurons.
* ``global``: one ball per window.
* ``oneshot``: random noise on the per-time-bin sphere.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from acorn._vendor import cebra
from acorn.train.adversarial import default_adv_alpha, init_adv_noise, pgd_step

TOL = 1e-5
EPS = 0.5
STEPS = 10
B, C, T = 4, 6, 36
PGD_STYLES = ("channel", "time_bin", "global")


def _radii(delta: torch.Tensor, style: str) -> torch.Tensor:
    """l2 norm of the perturbation, one value per ball of the given style."""
    if style == "channel":
        return delta.norm(dim=2)  # (B, C): over time
    if style in ("time_bin", "oneshot"):
        return delta.norm(dim=1)  # (B, T): over neurons
    return delta.reshape(delta.shape[0], -1).norm(dim=1)  # (B,)


def _reference(seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(B, C, T, generator=generator)


@pytest.mark.parametrize("style", PGD_STYLES)
def test_initial_noise_is_inside_the_ball(style):
    torch.manual_seed(0)
    reference = _reference()
    x_adv = init_adv_noise(reference, EPS, style, reference.device)
    assert x_adv.shape == reference.shape
    assert float(_radii(x_adv - reference, style).max()) <= EPS + TOL


@pytest.mark.parametrize("style", PGD_STYLES)
@pytest.mark.parametrize("alpha_scale", [1.0, 10.0])
def test_pgd_iterates_stay_inside_the_ball(style, alpha_scale):
    torch.manual_seed(1)
    reference = _reference()
    alpha = alpha_scale * default_adv_alpha(EPS, STEPS, style)
    x_adv = init_adv_noise(reference, EPS, style, reference.device)
    for _ in range(STEPS):
        grad = torch.randn_like(reference)
        x_adv = pgd_step(x_adv, grad, reference, EPS, alpha, style)
        assert float(_radii(x_adv - reference, style).max()) <= EPS + TOL


@pytest.mark.parametrize("style", ["channel", "time_bin"])
def test_large_steps_reach_the_boundary_of_each_ball(style):
    """With a step far larger than eps every ball is saturated: the projection is active."""
    torch.manual_seed(2)
    reference = _reference()
    x_adv = init_adv_noise(reference, EPS, style, reference.device)
    x_adv = pgd_step(x_adv, torch.randn_like(reference), reference, EPS, 100 * EPS, style)
    radii = _radii(x_adv - reference, style)
    torch.testing.assert_close(radii, torch.full_like(radii, EPS), atol=TOL, rtol=0)


def test_oneshot_noise_sits_exactly_on_the_sphere():
    torch.manual_seed(3)
    reference = _reference()
    x_adv = init_adv_noise(reference, EPS, "oneshot", reference.device)
    radii = _radii(x_adv - reference, "oneshot")
    assert radii.shape == (B, T)
    torch.testing.assert_close(radii, torch.full_like(radii, EPS), atol=TOL, rtol=0)


def test_geometries_differ():
    """The same perturbation is inside one style's ball and outside another's."""
    reference = _reference()
    delta = torch.zeros_like(reference)
    delta[:, 0, :] = EPS / (T**0.5) * 2.0  # one loud neuron: large time-course norm
    assert float(_radii(delta, "channel").max()) > EPS
    # per time bin, a single neuron carries it: the norm over neurons is small
    assert float(_radii(delta, "time_bin").max()) <= EPS


class _LinearEncoder(nn.Module):
    """Tiny random linear encoder: (B, C, T) -> unit-norm embedding of dimension 8."""

    def __init__(self, seed: int = 0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(torch.randn(8, C * T, generator=generator) / (C * T) ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.reshape(x.shape[0], -1) @ self.weight.T, dim=1)


@pytest.mark.parametrize("style", PGD_STYLES)
def test_ten_pgd_steps_increase_the_contrastive_loss(style):
    torch.manual_seed(4)
    encoder = _LinearEncoder()
    criterion = cebra.models.FixedCosineInfoNCE(0.4)
    reference = _reference(seed=5)
    positive = reference + 0.05 * torch.randn_like(reference)
    negative = _reference(seed=6)
    with torch.no_grad():
        pos, neg = encoder(positive), encoder(negative)
        clean_loss, _, _ = criterion(encoder(reference), pos, neg)

    alpha = default_adv_alpha(EPS, STEPS, style)
    x_adv = init_adv_noise(reference, EPS, style, reference.device)
    x_adv.requires_grad_(True)
    for _ in range(STEPS):
        loss, _, _ = criterion(encoder(x_adv), pos, neg)
        (grad,) = torch.autograd.grad(loss, x_adv)
        x_adv = pgd_step(x_adv, grad, reference, EPS, alpha, style)
        x_adv.requires_grad_(True)
    with torch.no_grad():
        adv_loss, _, _ = criterion(encoder(x_adv), pos, neg)

    assert float(adv_loss) > float(clean_loss)
    assert float(_radii(x_adv.detach() - reference, style).max()) <= EPS + TOL
