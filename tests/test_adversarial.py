"""Unit tests for adversarial L2 helpers."""

import pytest
import torch

from acorn.train.adversarial import (
    init_adv_noise,
    l2_adversarial_step,
    l2_normalize,
    min_l2_distance_data,
    pgd_step,
    proj_l2_ball,
)
from acorn.utils.l2_attack import fixed_radius_l2_noise, uses_pgd_loop
from tests.reference_acorn_time_bin_pgd import (
    reference_oneshot_init,
    reference_time_bin_init,
    reference_time_bin_step,
)


def test_l2_normalize_unit_norm():
    t = torch.randn(8, 4, 3)
    n = l2_normalize(t)
    norms = n.reshape(8, -1).norm(p=2, dim=1)
    assert torch.allclose(norms, torch.ones(8), atol=1e-5)


def test_proj_l2_ball_keeps_inside_points_and_clips_outside_ones_to_the_radius():
    orig = torch.zeros(3, 10)
    inside = torch.full((3, 10), 0.01)
    assert torch.allclose(proj_l2_ball(inside, orig, epsilon=1.0), inside, atol=1e-6)

    outside = torch.full((3, 10), 10.0)
    eps = 0.5
    delta = proj_l2_ball(outside, orig, epsilon=eps) - orig
    assert torch.allclose(delta.norm(p=2, dim=1), torch.full((3,), eps), atol=1e-5)


def test_min_l2_distance_data_two_points():
    x = torch.tensor([[0.0, 0.0], [3.0, 4.0]])
    d = min_l2_distance_data(x)
    assert abs(d - 5.0) < 1e-5


class _FakeBatch:
    def __init__(self, x: torch.Tensor):
        self.reference = x
        self.positive = x.clone()
        self.negative = x.clone()


class _FakeModel:
    def __init__(self):
        self.w = torch.nn.Parameter(torch.ones(1), requires_grad=True)
        self.encoded: list[torch.Tensor] = []

    def encode_windows(self, x, session_name):
        self.encoded.append(x.detach().clone())
        return x.reshape(x.size(0), -1).mean(dim=1, keepdim=True) * self.w


def test_l2_adversarial_step_calls_clip_grad_fn():
    called: list[int] = []
    model = _FakeModel()
    opt = torch.optim.SGD([model.w], lr=0.1)

    def _crit(r, p, n):
        return (r + p + n).pow(2).mean(), None, None

    l2_adversarial_step(
        model,
        opt,
        _FakeBatch(torch.randn(2, 3, 4)),
        "s",
        _crit,
        0.1,
        2,
        adv_style="global",
        clip_grad_fn=lambda: called.append(1),
    )
    assert called == [1]


@pytest.mark.parametrize("style", ["global", "channel", "time_bin", "oneshot"])
def test_l2_adversarial_step_trains_on_the_perturbed_window(style):
    """The final loss is computed on a perturbed reference window that stays inside the budget."""
    eps = 0.1
    x = torch.randn(2, 3, 4)
    model = _FakeModel()
    before = model.w.detach().clone()
    opt = torch.optim.SGD([model.w], lr=0.1)

    def _crit(r, p, n):
        return (r + p + n).pow(2).mean(), None, None

    loss = l2_adversarial_step(model, opt, _FakeBatch(x), "s", _crit, eps, 3, adv_style=style)
    assert torch.isfinite(loss)
    assert not torch.equal(model.w.detach(), before)
    # the last three encoder calls are (perturbed reference, positive, negative)
    perturbed, positive, negative = model.encoded[-3:]
    assert torch.equal(positive, x) and torch.equal(negative, x)
    delta = perturbed - x
    assert delta.abs().max() > 0  # the reference really is perturbed
    assert delta.abs().max() <= eps + 1e-6  # every l2 ball has radius eps


def test_random_noise_and_time_bin_perturbations_match_the_frozen_reference():
    reference = torch.randn(2, 5, 7)
    torch.manual_seed(0)
    oneshot = init_adv_noise(reference, 0.5, "oneshot", reference.device)
    torch.manual_seed(0)
    torch.testing.assert_close(oneshot, reference_oneshot_init(reference, 0.5))

    torch.manual_seed(0)
    time_bin = init_adv_noise(reference, 0.5, "time_bin", reference.device)
    torch.manual_seed(0)
    torch.testing.assert_close(time_bin, reference_time_bin_init(reference, 0.5))

    grad = torch.randn_like(reference)
    stepped = pgd_step(time_bin.clone(), grad, reference, 0.5, 0.1, "time_bin")
    expected = reference_time_bin_step(time_bin.clone(), grad, reference, 0.5, 0.1)
    torch.testing.assert_close(stepped, expected)


def test_single_sample_styles_have_no_pgd_loop():
    assert not uses_pgd_loop("oneshot")
    assert not uses_pgd_loop("gaussian")
    assert all(uses_pgd_loop(s) for s in ("channel", "time_bin", "global"))


def test_gaussian_init_is_a_step_of_radius_eps_per_neuron():
    x = torch.randn(3, 4, 5)
    out = init_adv_noise(x, 0.8, "gaussian", x.device)
    norms = (out - x).norm(p=2, dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, 0.8), atol=1e-5)


def test_fixed_radius_l2_noise_has_fixed_radius_per_channel_or_per_window():
    x = torch.zeros(2, 3, 5)
    channel = fixed_radius_l2_noise(x, 0.5, "channel")
    assert torch.allclose(channel.norm(p=2, dim=-1), torch.full((2, 3), 0.5), atol=1e-6)
    assert fixed_radius_l2_noise(x, 0.5, "channel").shape == x.shape
    window = fixed_radius_l2_noise(x, 0.1, "global")
    assert torch.allclose(window.flatten(1).norm(p=2, dim=1), torch.full((2,), 0.1), atol=1e-6)
    with pytest.raises(ValueError):
        fixed_radius_l2_noise(x, 0.1, "time_bin")


def _count_encodes(model):
    calls = {"n": 0}
    raw = model.encode_windows

    def counted(x, session_name):
        calls["n"] += 1
        return raw(x, session_name)

    model.encode_windows = counted
    return calls


def _criterion(r, p, n):
    return (r + p + n).pow(2).mean(), None, None


def test_l2_adversarial_step_can_recompute_positive_negative_each_inner_step():
    model = _FakeModel()
    calls = _count_encodes(model)
    opt = torch.optim.SGD([model.w], lr=0.1)
    steps = 4
    l2_adversarial_step(
        model,
        opt,
        _FakeBatch(torch.randn(2, 3, 4)),
        "s",
        _criterion,
        0.1,
        steps,
        adv_style="global",
        cache_pos_neg=False,
    )
    # Every inner step and the final loss encode reference, positive and negative.
    assert calls["n"] == 3 * (steps + 1)


def test_l2_adversarial_step_gaussian_skips_the_inner_loop():
    model = _FakeModel()
    calls = _count_encodes(model)
    opt = torch.optim.SGD([model.w], lr=0.1)
    l2_adversarial_step(
        model,
        opt,
        _FakeBatch(torch.randn(2, 3, 4)),
        "s",
        _criterion,
        0.1,
        10,
        adv_style="gaussian",
    )
    assert calls["n"] == 3


@pytest.mark.parametrize(("cache", "expected"), [(False, 4), (True, 2)])
def test_l2_adversarial_step_positive_negative_encodes_per_cache_setting(cache, expected):
    steps = 3
    model = _FakeModel()
    seen: dict[int, int] = {}
    raw = model.encode_windows

    def counted(x, session_name):
        seen[id(x)] = seen.get(id(x), 0) + 1
        return raw(x, session_name)

    model.encode_windows = counted
    batch = _FakeBatch(torch.randn(2, 3, 4))
    opt = torch.optim.SGD([model.w], lr=0.1)
    l2_adversarial_step(
        model,
        opt,
        batch,
        "s",
        _criterion,
        0.1,
        steps,
        adv_style="time_bin",
        cache_pos_neg=cache,
    )
    assert seen[id(batch.positive)] == expected
    assert seen[id(batch.negative)] == expected
    others = [n for k, n in seen.items() if k not in (id(batch.positive), id(batch.negative))]
    assert sum(others) == steps + 1
