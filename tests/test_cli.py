"""CLI wiring smoke test (no training)."""

from __future__ import annotations

import sys

from acorn.cli import main
from acorn.train.config import TrainConfig


def test_cli_main_builds_config_and_calls_train_model(monkeypatch):
    captured: dict = {}

    def _fake_train(config):
        captured["config"] = config
        return {"ok": True}

    monkeypatch.setattr("acorn.cli.train_model", _fake_train)
    monkeypatch.setattr(
        sys,
        "argv",
        ["acorn", "--output-dir", "cli_smoke", "--datasets", "jango", "--seed", "7"],
    )
    main()
    cfg = captured["config"]
    assert isinstance(cfg, TrainConfig)
    assert cfg.dataset_keys == ["jango"]
    assert cfg.seed == 7
    assert cfg.recipe == "offset36_gru"
    assert cfg.output_dir.endswith("runs/cli_smoke") or "cli_smoke" in cfg.output_dir
