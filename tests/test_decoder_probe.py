"""CPU smoke tests for post-hoc embedding decoder probes."""

from __future__ import annotations

import json
import math

import torch
import torch.nn as nn

from acorn.eval.decoder_probe import (
    encode_full_trajectory,
    evaluate_embedding_decoders,
    train_session_decoder,
)
from acorn.models.decoder_base import BaseGRUDecoder
from acorn.utils.history import HISTORY_FILENAME


class _FakeEncoderModel(nn.Module):
    def transform(self, x, session_key):
        return x

    def set_session_decoder(self, session_key, decoder):
        self._decoders = {session_key: decoder}


def test_encode_full_trajectory_restores_train_mode():
    model = _FakeEncoderModel()
    model.train()
    x = torch.randn(16, 8)
    out = encode_full_trajectory(model, "s", x, torch.device("cpu"))
    assert out.shape == (16, 8)
    assert model.training is True


def test_train_session_decoder_fixed_steps():
    model = _FakeEncoderModel()
    train_x = torch.randn(64, 8)
    train_y = torch.randn(64, 2)
    dec = train_session_decoder(
        model,
        "s",
        train_x,
        train_y,
        n_labels=2,
        device=torch.device("cpu"),
        n_steps=3,
        seed=0,
        use_val_checkpoint=False,
        decoder_cls=BaseGRUDecoder,
        ceb_out=8,
    )
    assert dec.best_epoch_ == 3
    score = dec.score(train_x, train_y, torch.device("cpu"))
    assert isinstance(score, float)
    assert math.isfinite(score)


def test_evaluate_embedding_decoders_single_day():
    model = _FakeEncoderModel()
    bundles = {
        "s": {
            "train_x": torch.randn(64, 8),
            "train_y": torch.randn(64, 2),
            "test_x": torch.randn(32, 8),
            "test_y": torch.randn(32, 2),
            "n_labels": 2,
            "num_days": 1,
            "dataset_name": "fake",
            "use_smooth": True,
            "xds_smooth": False,
            "dayk_idx": 0,
        }
    }
    metrics = evaluate_embedding_decoders(
        model,
        loader=None,
        bundles=bundles,
        device=torch.device("cpu"),
        n_decoder_steps=2,
        seed=0,
        decoder_val_checkpoint=False,
        decoder_cls=BaseGRUDecoder,
        ceb_out=8,
    )
    assert "s" in metrics
    assert "r2_holdout" in metrics["s"]
    assert metrics["s"]["r2_other_days"] == {}
    assert "s" in model._decoders


def test_evaluate_embedding_decoders_writes_history(tmp_path):
    model = _FakeEncoderModel()
    bundles = {
        "s": {
            "train_x": torch.randn(64, 8),
            "train_y": torch.randn(64, 2),
            "test_x": torch.randn(32, 8),
            "test_y": torch.randn(32, 2),
            "n_labels": 2,
            "num_days": 1,
            "dataset_name": "fake",
            "use_smooth": True,
            "xds_smooth": False,
            "dayk_idx": 0,
        }
    }
    metrics = evaluate_embedding_decoders(
        model,
        loader=None,
        bundles=bundles,
        device=torch.device("cpu"),
        n_decoder_steps=2,
        seed=0,
        decoder_val_checkpoint=True,
        decoder_cls=BaseGRUDecoder,
        ceb_out=8,
        out_dir=tmp_path,
    )
    assert "s" in metrics
    rows = [
        json.loads(line)
        for line in (tmp_path / HISTORY_FILENAME).read_text(encoding="utf-8").splitlines()
    ]
    epoch_rows = [row for row in rows if row["phase"] == "decoder_epoch"]
    assert [row["epoch"] for row in epoch_rows] == [1, 2]
    assert any(row["phase"] == "decoder_result" for row in rows)
    ckpt = tmp_path / "decoder_s_best.pt"
    assert ckpt.is_file()
    loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert loaded
