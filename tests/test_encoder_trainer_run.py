"""EncoderTrainer.run with synthetic sessions (CPU)."""

from __future__ import annotations

import math

import torch

from acorn.models.multi_session import MultiSessionModel
from acorn.train.encoder_trainer import EncoderTrainer


def _tiny_encoder_run(tmp_path, monkeypatch, *, adv: bool, adv_steps: int):
    device = torch.device("cpu")
    monkeypatch.chdir(tmp_path)  # any checkpoint written relative to the cwd would land here
    torch.manual_seed(0)
    model = MultiSessionModel(hidden_dim=32, embedding_dim=8)
    model.add_session("s", num_neurons=16, n_labels=2, use_smooth=False)
    model.to(device)
    t = 80
    bundles = {
        "s": {
            "train_x": torch.randn(t, 16, device=device),
            "train_y": torch.randn(t, 2, device=device),
        }
    }
    args = {
        "nBatch": 4,
        "batchSize": 8,
        "time_offset": 4,
        "temperature": 0.4,
        "enc_lr": 3e-5,
        "adv": adv,
        "adv_steps": adv_steps,
        "adv_eps_mode": "fixed",
        "encoder_val_checkpoint": True,
        "encoder_min_epochs": 4,
        "encoder_patience": 4,
    }
    result = EncoderTrainer(model, bundles, device, args).run()
    assert result["encoder_val_checkpoint"] is True
    assert not list(tmp_path.iterdir())  # best weights stay in RAM, nothing is written
    history = result["history"]
    step_rows = [row for row in history if row["phase"] == "encoder_step"]
    assert len(step_rows) == args["nBatch"]
    for row in step_rows:
        for value in row["losses"].values():
            assert math.isfinite(value)
        if adv:
            assert math.isfinite(row["adv"])
    assert any(row["phase"] == "encoder_best" for row in history)
    assert result["encoder_best_step"] >= 1
    assert math.isfinite(result["encoder_best_val_loss"])
    return result, model


def test_encoder_trainer_run_keeps_best_weights_in_ram(tmp_path, monkeypatch):
    _tiny_encoder_run(tmp_path, monkeypatch, adv=False, adv_steps=1)


def test_encoder_trainer_run_adv_keeps_history_in_ram(tmp_path, monkeypatch):
    _tiny_encoder_run(tmp_path, monkeypatch, adv=True, adv_steps=2)
