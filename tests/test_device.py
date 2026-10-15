"""Device policy helpers: resolve, sklearn adapter, and CUDA activation."""

from __future__ import annotations

import pytest
import torch

from acorn.utils.device import (
    activate_torch_device,
    cebra_sklearn_device,
    resolve_device,
)


@pytest.mark.parametrize(
    "requested, cuda_available, expected",
    [
        ("auto", True, torch.device("cuda:0")),
        ("auto", False, torch.device("cpu")),
        ("CPU", False, torch.device("cpu")),
        ("cuda", True, torch.device("cuda:0")),
        ("CUDA:0", True, torch.device("cuda:0")),
        (torch.device("cuda:0"), True, torch.device("cuda:0")),
    ],
)
def test_resolve_device_maps_a_request_to_one_concrete_device(
    monkeypatch, requested, cuda_available, expected
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    device = resolve_device(requested)
    assert device == expected
    assert device.index == expected.index


@pytest.mark.parametrize(
    "requested, cuda_available, keyword",
    [
        ("cuda", False, "cuda"),  # asked for a GPU on a CPU-only machine
        ("cuda:1", True, "single GPU"),  # only device 0 is supported
        ("cuda:1", False, "single GPU"),
        (torch.device("cuda:1"), True, "single GPU"),
        ("mps", True, "mps"),
    ],
)
def test_resolve_device_rejects_unsupported_requests(
    monkeypatch, requested, cuda_available, keyword
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(ValueError, match=keyword):
        resolve_device(requested)


def test_cebra_sklearn_device_adapter():
    # a concrete index becomes the string sklearn expects; everything else passes through
    assert cebra_sklearn_device(torch.device("cuda:0")) == "cuda:0"
    for device in (torch.device("cuda"), torch.device("cpu")):
        assert cebra_sklearn_device(device) is device
    with pytest.raises(TypeError):
        cebra_sklearn_device("cuda:0")  # type: ignore[arg-type]


def test_activate_torch_device_set_device_iff_indexed(monkeypatch):
    called: list[object] = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: called.append(index))

    activate_torch_device(torch.device("cpu"))
    activate_torch_device(torch.device("cuda"))
    assert called == []

    activate_torch_device(torch.device("cuda:0"))
    assert called == [0]
    assert isinstance(called[0], int)
