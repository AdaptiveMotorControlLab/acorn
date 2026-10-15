"""AMP helper: bf16 autocast on CUDA, disabled on CPU."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch

from acorn.utils.amp import amp_ctx
from tests.conftest import requires_cuda


def test_amp_ctx_cpu_is_disabled():
    ctx = amp_ctx(torch.device("cpu"))
    assert isinstance(ctx, nullcontext)
    x = torch.ones(2, dtype=torch.float32)
    with ctx:
        y = x + x
    assert y.dtype == torch.float32


def test_amp_ctx_cuda_requests_bf16(monkeypatch):
    called: dict = {}

    def _fake_autocast(device_type, dtype=None, enabled=True, **kwargs):
        called["device_type"] = device_type
        called["dtype"] = dtype
        called["enabled"] = enabled
        return nullcontext()

    monkeypatch.setattr(torch, "autocast", _fake_autocast)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    amp_ctx(torch.device("cuda"))
    assert called == {
        "device_type": "cuda",
        "dtype": torch.bfloat16,
        "enabled": True,
    }


def test_amp_ctx_pre_ampere_cuda_is_disabled(monkeypatch):
    called: dict = {}

    def _fake_autocast(device_type, dtype=None, enabled=True, **kwargs):
        called["autocast"] = True
        return nullcontext()

    monkeypatch.setattr(torch, "autocast", _fake_autocast)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    ctx = amp_ctx(torch.device("cuda"))
    # No bf16: ``amp_ctx`` returns a plain ``nullcontext`` and never requests autocast.
    assert isinstance(ctx, nullcontext)
    assert "autocast" not in called


@pytest.mark.gpu
@requires_cuda
@pytest.mark.skipif(not torch.cuda.is_bf16_supported(), reason="bf16 not supported")
def test_amp_ctx_cuda_matmul_is_bf16():
    a = torch.randn(8, 8, device="cuda", dtype=torch.float32)
    b = torch.randn(8, 8, device="cuda", dtype=torch.float32)
    with amp_ctx(torch.device("cuda")):
        c = a @ b
    assert c.dtype == torch.bfloat16
