"""Sequence-format runner: load sessions, train jointly, eval CER, export logits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from acorn.data.sequence.loaders import load_sequence_session
from acorn.eval.sequence.ctc_probe import evaluate_sequence_sessions
from acorn.eval.sequence.export import export_all_sessions
from acorn.models.registry import get_sequence_recipe
from acorn.train.config import set_seed
from acorn.train.sequence.config import SequenceTrainConfig
from acorn.utils.constants import DATA_DIR
from acorn.utils.device import activate_torch_device, resolve_device


def train_sequence_model(config: SequenceTrainConfig) -> dict:
    set_seed(config.seed)
    device = resolve_device(config.device)
    activate_torch_device(device)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = {}
    for key in config.dataset_keys:
        sessions[key] = load_sequence_session(key, assume_yes=config.assume_yes)

    spec = get_sequence_recipe(config.recipe)
    model = spec.build_multi(
        ceb_hidden=config.ceb_hidden,
        ceb_out=config.ceb_out,
        kernel=config.kernel,
        stride=config.stride,
        hidden=config.hidden,
        layers=config.layers,
        dropout=config.dropout,
        bidir=config.bidir,
    )
    for key in config.dataset_keys:
        session = sessions[key]
        model.add_session(
            session.session_key,
            session.n_features,
            session.task_key,
            use_smooth=session.use_smooth,
        )
        model.add_task_head(session.task_key, session.num_classes)

    model.to(device)
    print(f"Sequence datasets: {', '.join(config.dataset_keys)}")
    print(f"Device           : {device}")
    print(f"Data dir         : {DATA_DIR}")
    print(f"Recipe           : {spec.display_name} ({config.recipe})")
    print(f"nBatch           : {config.n_batch}  batchSize={config.batch_size}")
    print(f"enc_lr           : {config.enc_lr}")
    print(f"Total params     : {sum(p.numel() for p in model.parameters()):,}")

    trainer = spec.trainer_cls(model, sessions, device, config)
    train_metrics = trainer.run()
    model.eval()

    per_dataset = evaluate_sequence_sessions(
        model, sessions, device, batch_size=config.batch_size, out_dir=out_dir, use_final=True
    )
    export_all_sessions(model, sessions, device, out_dir, batch_size=config.batch_size)

    checkpoint_path = out_dir / "checkpoint.pt"
    torch.save(
        {
            "mode": "sequence",
            "recipe": config.recipe,
            "model": model.state_dict(),
            "datasets": list(config.dataset_keys),
            "n_features": {k: sessions[k].n_features for k in config.dataset_keys},
            "task_key": {k: sessions[k].task_key for k in config.dataset_keys},
        },
        checkpoint_path,
    )
    cers = [m["cer"] for m in per_dataset.values()]
    metrics = {
        "mode": "sequence",
        "recipe": config.recipe,
        "datasets": list(config.dataset_keys),
        "seed": config.seed,
        "nBatch": config.n_batch,
        "batchSize": config.batch_size,
        "enc_lr": config.enc_lr,
        "amp": "bfloat16" if device.type == "cuda" else "off",
        "device": config.device,
        "resolved_device": str(device),
        "adv": config.adv.enabled,
        "adv_eps": config.adv.eps if config.adv.enabled else None,
        "per_dataset": per_dataset,
        "cer_mean": float(np.mean(cers)) if cers else float("nan"),
        "best_cer": train_metrics.get("best_cer"),
        "checkpoint_path": str(checkpoint_path),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Saved metrics to {out_dir / 'metrics.json'}")
    return metrics
