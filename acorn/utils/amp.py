"""Shared AMP (bf16 autocast) helpers used by train and eval."""

from __future__ import annotations

from contextlib import nullcontext

import torch


def bf16_available(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major >= 8 and bool(torch.cuda.is_bf16_supported())


def amp_ctx(device: torch.device):
    """Use bfloat16 autocast when supported; otherwise keep the selected device's precision."""
    if not bf16_available(device):
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)
