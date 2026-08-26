"""CPU end-to-end EncoderTrainer.run with synthetic sessions."""

from __future__ import annotations

import json

import torch

from acorn.models.multi_session import MultiSessionModel
from acorn.train.encoder_trainer import EncoderTrainer
from acorn.utils.history import HISTORY_FILENAME


def test_encoder_trainer_run_writes_history_and_best_checkpoint(tmp_path):
    torch.manual_seed(0)
    device = torch.device("cpu")
    model = MultiSessionModel(ceb_hidden=32, ceb_out=8)
    model.add_session("s", num_neurons=16, n_labels=2, use_smooth=False)
    model.to(device)

    t = 80
    bundles = {
        "s": {
            "train_x": torch.randn(t, 16),
            "train_y": torch.randn(t, 2),
        }
    }
    args = {
        "nBatch": 4,
        "batchSize": 8,
        "time_offset": 4,
        "temperature": 0.4,
        "enc_lr": 3e-5,
        "adv": False,
        "encoder_val_checkpoint": True,
        "output_dir": str(tmp_path),
    }
    result = EncoderTrainer(model, bundles, device, args).run()
    assert result["encoder_val_checkpoint"] is True
    assert (tmp_path / "encoder_best.pt").is_file()
    rows = [
        json.loads(line)
        for line in (tmp_path / HISTORY_FILENAME).read_text(encoding="utf-8").splitlines()
    ]
    step_rows = [row for row in rows if row["phase"] == "encoder_step"]
    assert len(step_rows) == args["nBatch"]
    assert {row["step"] for row in step_rows} == set(range(args["nBatch"]))
    assert any(row["phase"] == "encoder_best" for row in rows)
    loaded = torch.load(tmp_path / "encoder_best.pt", map_location="cpu", weights_only=True)
    assert loaded
