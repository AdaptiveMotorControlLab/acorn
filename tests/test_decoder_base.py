"""CPU tests for GRU probe windowing, packing skip, and batched score."""

from __future__ import annotations

import math

import torch
from sklearn.metrics import r2_score

from acorn.models.decoder_base import (
    BaseGRUDecoder,
    _nonoverlapping_window_index,
    sample_embedding_windows,
)


def test_sample_embedding_windows_matches_stacked_slices():
    torch.manual_seed(0)
    x = torch.randn(40, 5)
    y = torch.randn(40, 2)
    torch.manual_seed(1)
    got_x, got_y, lengths = sample_embedding_windows(x, y, 8, 6, torch.device("cpu"))

    torch.manual_seed(1)
    starts = torch.randint(0, 40 - 6 + 1, (8,))
    expect_x = torch.stack([x[int(s) : int(s) + 6] for s in starts])
    expect_y = torch.stack([y[int(s) : int(s) + 6] for s in starts])
    assert torch.equal(got_x, expect_x)
    assert torch.equal(got_y, expect_y)
    assert torch.equal(lengths, torch.full((8,), 6, dtype=torch.long))


def test_forward_skips_pack_when_lengths_constant():
    torch.manual_seed(0)
    dec = BaseGRUDecoder(
        ceb_out=4,
        hidden=8,
        layers=1,
        dropout=0.0,
        n_labels=2,
        window_size=10,
        device=torch.device("cpu"),
    )
    dec.eval()
    embs = torch.randn(4, 10, 4)
    lengths = torch.full((4,), 10, dtype=torch.long)
    with torch.no_grad():
        packed_path = dec.forward(embs, lengths)
        unpacked_path = dec.forward(embs, None)
    assert packed_path.shape == unpacked_path.shape
    assert torch.allclose(packed_path, unpacked_path, atol=1e-5, rtol=1e-5)


def test_forward_still_packs_variable_lengths():
    torch.manual_seed(0)
    dec = BaseGRUDecoder(
        ceb_out=4,
        hidden=8,
        layers=1,
        dropout=0.0,
        n_labels=2,
        window_size=8,
        device=torch.device("cpu"),
    )
    embs = torch.randn(2, 8, 4)
    lengths = torch.tensor([8, 5])
    out = dec.forward(embs, lengths)
    assert out.shape[0] == 2
    assert out.shape[-1] == 2


def test_score_matches_per_window_loop():
    torch.manual_seed(0)
    dec = BaseGRUDecoder(
        ceb_out=4,
        hidden=8,
        layers=1,
        dropout=0.0,
        n_labels=2,
        window_size=8,
        device=torch.device("cpu"),
    )
    dec.eval()
    x = torch.randn(40, 4)
    y = torch.randn(40, 2)
    batched = dec.score(x, y, torch.device("cpu"))

    window_size = 8
    preds, labels = [], []
    with torch.no_grad():
        for start in range(0, x.shape[0] - window_size + 1, window_size):
            x_win = x[start : start + window_size].unsqueeze(0)
            pred = dec.forward(x_win, None).squeeze(0)
            preds.append(pred)
            labels.append(y[start : start + window_size])
    expect = float(
        r2_score(
            torch.cat(labels).numpy(),
            torch.cat(preds).numpy(),
            multioutput="uniform_average",
        )
    )
    assert math.isfinite(batched)
    assert abs(batched - expect) < 1e-6


def test_nonoverlapping_index_matches_range():
    idx = _nonoverlapping_window_index(1000, 512, torch.device("cpu"))
    starts = list(range(0, 1000 - 512 + 1, 512))
    assert idx is not None
    assert idx.shape == (len(starts), 512)
    assert idx[0, 0].item() == 0
    assert idx[-1, 0].item() == starts[-1]
