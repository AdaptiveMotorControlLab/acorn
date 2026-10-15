"""Frozen reference of the training-time perturbations with a per-time-bin budget.

Verbatim, dependency-free copies of the random-noise initialisation (``oneshot`` and ``time_bin``)
and of one ``time_bin`` PGD step, kept to check ``acorn.train.adversarial``. Windows have shape
``(batch, neurons, time)``; the l2 norm is taken over neurons, one ball per time bin.
"""

from __future__ import annotations

import torch


def reference_oneshot_init(reference: torch.Tensor, eps: float) -> torch.Tensor:
    x_adv = reference.clone().detach().permute(0, 2, 1)
    noise = torch.randn_like(x_adv)
    noise_norm = noise.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
    noise = noise / noise_norm
    x_adv = x_adv + eps * noise
    return x_adv.permute(0, 2, 1).detach()


def reference_time_bin_init(reference: torch.Tensor, eps: float) -> torch.Tensor:
    x_adv = reference.clone().detach().permute(0, 2, 1)
    noise = torch.randn_like(x_adv)
    noise_norm = noise.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
    noise_normalized = noise / noise_norm
    noise_normalized *= torch.rand((noise.shape[0], noise.shape[1], 1), device=noise.device) * eps
    x_adv = x_adv + noise_normalized
    return x_adv.permute(0, 2, 1).detach()


def reference_time_bin_step(x_adv, grad, reference, eps, alpha) -> torch.Tensor:
    grad = grad.permute(0, 2, 1)
    x_adv = x_adv.permute(0, 2, 1)
    grad_norm = grad.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
    x_adv = (x_adv + alpha * (grad / grad_norm)).detach()
    delta = x_adv - reference.permute(0, 2, 1)
    delta_norm = delta.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
    scale = torch.clamp(eps / delta_norm, max=1.0)
    delta = delta * scale
    return (reference + delta.permute(0, 2, 1)).detach()
