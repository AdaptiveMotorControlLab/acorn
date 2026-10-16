"""Shared validation-split and early-stopping settings."""

from __future__ import annotations

import torch

VAL_FRAC = 0.2
MIN_EPOCHS = 10000
PATIENCE = 2000
MIN_EPOCHS_FRAC = 0.7
PATIENCE_FRAC = 0.2
ENCODER_VAL_EVERY = 500  # default encoder validation / checkpoint interval (steps)


def early_stop_schedule(n_steps: int) -> tuple[int, int]:
    """Early-stop schedule relative to the step budget."""
    return max(1, int(MIN_EPOCHS_FRAC * n_steps)), max(1, int(PATIENCE_FRAC * n_steps))


def split_time_aware(x: torch.Tensor, y: torch.Tensor, frac: float = VAL_FRAC):
    """Hold out the last ``frac`` of the timeline for validation."""
    n = x.shape[0]
    v = max(1, int(frac * n))
    if n <= v + 1:
        v = max(1, n // 5)
    if n - v < 1:
        return x, y, x[-1:], y[-1:]
    return x[:-v], y[:-v], x[-v:], y[-v:]
