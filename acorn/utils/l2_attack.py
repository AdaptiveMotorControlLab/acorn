"""Pure l2 attack primitives (leaf module, no ``acorn.train`` / ``acorn.models`` imports).

Perturbations act on windows (batch, neurons, time) or decoder windows (batch, time,
embedding). The ``style`` of a perturbation fixes the shape of its l2 ball (see
:class:`~acorn.train.config.AdvConfig`):

* ``channel``: one ball per slice of the last axis (per neuron over time for encoder
  windows; per time bin over the embedding for decoder windows).
* ``time_bin``: one ball per time bin, norm over neurons (encoder windows only).
* ``global``: one ball per window.
* ``oneshot``: random noise on the per-time-bin sphere, no PGD loop.
* ``gaussian``: random noise on the ``channel`` sphere at radius eps, no PGD loop.
"""

from __future__ import annotations

import torch

from acorn.utils.legacy import normalize_adv_style


def l2_normalize(t: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    flat = t.reshape(t.size(0), -1)
    norm = flat.norm(p=2, dim=1, keepdim=True).clamp(min=eps)
    return t / norm.view(-1, *([1] * (t.dim() - 1)))


def fixed_radius_l2_noise(t: torch.Tensor, eps: float, style: str = "global") -> torch.Tensor:
    """Gaussian noise of fixed l2 radius ``eps``.

    ``channel`` gives each final-axis window an independent radius ``eps``;
    ``global`` gives each batch item one radius across all non-batch axes.
    """
    noise = torch.randn_like(t)
    style = normalize_adv_style(style)
    if style == "channel":
        norm = noise.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
        return noise / norm * eps
    if style == "global":
        return l2_normalize(noise) * eps
    raise ValueError("style must be 'channel' or 'global'")


def rand_radius_like(t: torch.Tensor) -> torch.Tensor:
    return torch.rand([t.size(0)] + [1] * (t.dim() - 1), device=t.device)


def proj_l2_ball(adv: torch.Tensor, orig: torch.Tensor, epsilon: float) -> torch.Tensor:
    delta = adv - orig
    flat = delta.reshape(delta.size(0), -1)
    norm = flat.norm(p=2, dim=1, keepdim=True).clamp(min=1e-12)
    factor = torch.where(norm > epsilon, norm / epsilon, torch.ones_like(norm))
    delta = delta / factor.view(-1, *([1] * (delta.dim() - 1)))
    return orig + delta


def uses_pgd_loop(adv_style: str) -> bool:
    """False for the single-sample styles (``oneshot``, ``gaussian``): no PGD inner loop."""
    return normalize_adv_style(adv_style) not in {"oneshot", "gaussian"}


def init_adv_noise(reference: torch.Tensor, adv_eps: float, adv_style: str, device: torch.device):
    """Initialize an l2 perturbation of ``reference`` (B, neurons, T) for the given style.

    ``oneshot`` and ``time_bin`` permute (B, C, T) to (B, T, C) so the norm runs over neurons.
    """
    adv_style = normalize_adv_style(adv_style)
    if adv_style == "gaussian":
        return (reference + fixed_radius_l2_noise(reference, adv_eps, "channel")).detach()
    if adv_style == "oneshot":
        x_adv = reference.clone().detach().permute(0, 2, 1)
        noise = torch.randn_like(x_adv)
        noise_norm = noise.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
        noise = noise / noise_norm
        x_adv = x_adv + adv_eps * noise
        return x_adv.permute(0, 2, 1).detach()
    if adv_style == "time_bin":
        x_adv = reference.clone().detach().permute(0, 2, 1)
        noise = torch.randn_like(x_adv)
        noise_norm = noise.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
        noise_normalized = noise / noise_norm
        noise_normalized *= torch.rand((noise.shape[0], noise.shape[1], 1), device=device) * adv_eps
        x_adv = x_adv + noise_normalized
        return x_adv.permute(0, 2, 1).detach()
    if adv_style == "channel":
        noise = torch.randn_like(reference)
        noise_norm = noise.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
        noise = noise / noise_norm
        noise *= torch.rand(reference.shape[0], reference.shape[1], 1, device=device) * adv_eps
        return (reference + noise).detach()
    noise = l2_normalize(torch.randn_like(reference))
    return (reference + noise * rand_radius_like(reference) * adv_eps).clone().detach()


def pgd_step(x_adv, grad, reference, adv_eps, alpha, adv_style):
    """One normalized-gradient ascent step, then projection onto the style's l2 ball."""
    adv_style = normalize_adv_style(adv_style)
    with torch.no_grad():
        if adv_style == "time_bin":
            grad = grad.permute(0, 2, 1)
            x_adv = x_adv.permute(0, 2, 1)
            grad_norm = grad.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            x_adv = (x_adv + alpha * (grad / grad_norm)).detach()
            delta = x_adv - reference.permute(0, 2, 1)
            delta_norm = delta.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            scale = torch.clamp(adv_eps / delta_norm, max=1.0)
            delta = delta * scale
            return (reference + delta.permute(0, 2, 1)).detach()
        if adv_style == "channel":
            grad_norm = grad.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            x_adv = (x_adv + alpha * grad / grad_norm).detach()
            delta = x_adv - reference
            delta_norm = delta.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            return (reference + delta * torch.clamp(adv_eps / delta_norm, max=1.0)).detach()
        x_adv = x_adv + alpha * l2_normalize(grad)
        return proj_l2_ball(x_adv, reference, adv_eps)


def default_adv_alpha(adv_eps: float, adv_steps: int, adv_style: str) -> float:
    if normalize_adv_style(adv_style) == "channel":
        return 2.0 * adv_eps / adv_steps
    return adv_eps / 5.0
