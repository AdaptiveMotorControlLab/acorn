"""PGD training step on contrastive windows, plus the encoder-side l2 helpers.

The pure l2 primitives live in :mod:`acorn.utils.l2_attack` and are re-exported here.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from scipy.spatial import cKDTree

from acorn.log import get_logger
from acorn.utils.amp import amp_ctx
from acorn.utils.l2_attack import (  # noqa: F401  (re-exported)
    default_adv_alpha,
    fixed_radius_l2_noise,
    init_adv_noise,
    l2_normalize,
    pgd_step,
    proj_l2_ball,
    rand_radius_like,
    uses_pgd_loop,
)
from acorn.utils.legacy import normalize_adv_style

logger = get_logger(__name__)


def min_l2_distance_data(x: torch.Tensor, max_samples: int = 10_000) -> float:
    arr = x.float().cpu().numpy()
    if arr.shape[0] > max_samples:
        idx = np.random.choice(arr.shape[0], max_samples, replace=False)
        arr = arr[idx]
    arr = np.unique(arr, axis=0)
    if len(arr) < 2:
        return 1.0
    tree = cKDTree(arr)
    dists, _ = tree.query(arr, k=2, workers=-1)
    return float(np.min(dists[:, 1]))


def l2_adversarial_step(
    model,
    optimizer,
    batch,
    session_name,
    criterion,
    adv_eps,
    adv_steps,
    adv_style: str = "global",
    adv_alpha: float | None = None,
    clip_grad_fn: Callable[[], None] | None = None,
    cache_pos_neg: bool = True,
):
    """l2 attack on contrastive windows, then a second optimizer step.

    ``oneshot`` and ``gaussian`` are a single ball sample with no inner PGD loop.
    ``cache_pos_neg=False`` re-encodes the positive and negative windows at every inner step.
    ``time_bin`` is a per-time-bin l2 ball over neurons, ``channel`` a per-neuron ball over
    time, and ``global`` one ball per window.
    """
    adv_style = normalize_adv_style(adv_style)
    alpha = adv_alpha if adv_alpha is not None else default_adv_alpha(adv_eps, adv_steps, adv_style)
    device = batch.reference.device
    x_adv = init_adv_noise(batch.reference, adv_eps, adv_style, device)
    if uses_pgd_loop(adv_style):
        if cache_pos_neg:
            with torch.no_grad(), amp_ctx(device):
                p_fixed = model.encode_windows(batch.positive, session_name)
                n_fixed = model.encode_windows(batch.negative, session_name)
        x_adv.requires_grad_(True)
        for _ in range(adv_steps):
            with amp_ctx(device):
                r_adv = model.encode_windows(x_adv, session_name)
                if cache_pos_neg:
                    p, n = p_fixed, n_fixed
                else:
                    p = model.encode_windows(batch.positive, session_name)
                    n = model.encode_windows(batch.negative, session_name)
                adv_loss, _, _ = criterion(r_adv, p, n)
            (grad_x,) = torch.autograd.grad(adv_loss, x_adv, retain_graph=False, create_graph=False)
            x_adv = pgd_step(x_adv, grad_x, batch.reference, adv_eps, alpha, adv_style)
            x_adv.requires_grad_(True)
        x_adv.requires_grad_(False)

    optimizer.zero_grad(set_to_none=True)
    with amp_ctx(device):
        r_adv = model.encode_windows(x_adv, session_name)
        p = model.encode_windows(batch.positive, session_name)
        n = model.encode_windows(batch.negative, session_name)
        adv_loss, _, _ = criterion(r_adv, p, n)
    if torch.isfinite(adv_loss):
        adv_loss.backward()
        if clip_grad_fn is not None:
            clip_grad_fn()
        optimizer.step()
    return adv_loss


def resolve_session_adv_eps(bundles, adv_eps, adv_eps_mode):
    """Return per-session L2 eps. ``min_dist_half`` uses 0.5 * nearest-neighbor L2 on seen-day train bins."""
    session_eps = {}
    for key, bundle in bundles.items():
        if adv_eps_mode == "min_dist_half":
            d = min_l2_distance_data(bundle["train_x"])
            session_eps[key] = 0.5 * d
            logger.info(
                "[AdvEps] %s: min_l2=%.4f → eps=%.4f (min_dist_half)",
                key,
                d,
                session_eps[key],
            )
        else:
            session_eps[key] = float(adv_eps)
    return session_eps
