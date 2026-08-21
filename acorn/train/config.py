"""Train hyperparameters and CLI (single source of truth for mgd8 defaults)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from acorn.data.registry import DATASETS
from acorn.models.registry import DEFAULT_RECIPE, list_recipes

DEFAULT_DATASETS = ",".join(DATASETS)
N_BATCHES = 30000
N_DECODER_BATCHES = 30000


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AdvConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    eps: float = 0.8
    eps_mode: str = "fixed"  # fixed | min_dist_half
    norm: str = "l2"
    style: str = "bin"  # global | bin
    alpha: float | None = None
    steps: int = 10


class TrainConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_keys: list[str]
    output_dir: str
    seed: int = 42
    offset: int = 4
    batch_size: int = 256
    n_batch: int = N_BATCHES
    n_decoder_batches: int = N_DECODER_BATCHES
    ceb_out: int = 64
    ceb_hidden: int = 256
    temperature: float = 0.4
    enc_lr: float = 3e-5
    window: int = 256
    time_offset: int = 4
    encoder_val_checkpoint: bool = True
    decoder_val_checkpoint: bool = True
    recipe: str = DEFAULT_RECIPE
    adv: AdvConfig = Field(default_factory=AdvConfig)

    def to_legacy_dict(self) -> dict[str, Any]:
        """Dict shape expected by the runner / encoder trainer (legacy key names)."""
        return {
            "dataset_keys": list(self.dataset_keys),
            "output_dir": self.output_dir,
            "offset": self.offset,
            "batchSize": self.batch_size,
            "nBatch": self.n_batch,
            "n_decoder_batches": self.n_decoder_batches,
            "ceb_out": self.ceb_out,
            "ceb_hidden": self.ceb_hidden,
            "temperature": self.temperature,
            "enc_lr": self.enc_lr,
            "adv": self.adv.enabled,
            "adv_eps": self.adv.eps,
            "adv_eps_mode": self.adv.eps_mode,
            "adv_norm": self.adv.norm,
            "adv_style": self.adv.style,
            "adv_alpha": self.adv.alpha,
            "adv_steps": self.adv.steps,
            "window": self.window,
            "seed": self.seed,
            "time_offset": self.time_offset,
            "encoder_val_checkpoint": self.encoder_val_checkpoint,
            "decoder_val_checkpoint": self.decoder_val_checkpoint,
            "recipe": self.recipe,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-dataset GRU+CEBRA training.")
    parser.add_argument(
        "--datasets",
        type=str,
        default=DEFAULT_DATASETS,
        help="Comma-separated dataset keys.",
    )
    parser.add_argument(
        "--recipe",
        type=str,
        default=DEFAULT_RECIPE,
        choices=list_recipes() or [DEFAULT_RECIPE],
        help="Registered recipe (see acorn.models.registry).",
    )
    parser.add_argument("--offset", type=int, default=4)
    parser.add_argument("--batchSize", type=int, default=256)
    parser.add_argument("--nBatch", type=int, default=N_BATCHES)
    parser.add_argument(
        "--n-decoder-batches",
        "--nDecoderBatches",
        dest="n_decoder_batches",
        type=int,
        default=N_DECODER_BATCHES,
    )
    parser.add_argument("--ceb_out", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument(
        "--enc-lr",
        dest="enc_lr",
        type=float,
        default=3e-5,
        help="AdamW learning rate for CEBRA encoder (default: 3e-5).",
    )
    parser.add_argument("--adv", action="store_true", default=True)
    parser.add_argument(
        "--no-adv", action="store_true", help="Disable adversarial encoder training."
    )
    parser.add_argument("--adv_eps", type=float, default=AdvConfig().eps)
    parser.add_argument(
        "--adv-eps-mode",
        dest="adv_eps_mode",
        choices=("fixed", "min_dist_half"),
        default="fixed",
        help="fixed: use --adv_eps; min_dist_half: per-session 0.5 * nearest-neighbor L2 on day-0 train bins.",
    )
    parser.add_argument("--adv_norm", type=str, default="l2")
    parser.add_argument(
        "--adv-style",
        dest="adv_style",
        choices=("global", "bin"),
        default="bin",
        help="L2 PGD: global (macorn per-sample) or bin (per time-bin channel).",
    )
    parser.add_argument(
        "--adv-alpha",
        dest="adv_alpha",
        type=float,
        default=None,
        help="PGD step size (default: eps/5 global, 2*eps/steps bin).",
    )
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        "--outputDir",
        dest="output_dir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--time-offset",
        type=int,
        default=4,
        help="CEBRA time_delta offset (behavior-guided contrastive).",
    )
    parser.add_argument(
        "--no-encoder-val-checkpoint",
        action="store_true",
        help="Train encoder for fixed nBatch steps (no val early-stop / best checkpoint).",
    )
    parser.add_argument(
        "--no-decoder-val-checkpoint",
        action="store_true",
        help="Train decoders for fixed n-decoder-batches (no val early-stop / best checkpoint).",
    )
    return parser


def parse_dataset_list(raw: str) -> list[str]:
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    unknown = [k for k in keys if k not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown dataset keys: {unknown}. Choices: {list(DATASETS)}")
    return keys


def config_from_cli(cli: argparse.Namespace) -> TrainConfig:
    adv_enabled = cli.adv and not cli.no_adv
    output_dir = (Path("runs") / cli.output_dir).resolve()
    return TrainConfig(
        dataset_keys=parse_dataset_list(cli.datasets),
        output_dir=str(output_dir),
        seed=cli.seed,
        offset=cli.offset,
        batch_size=cli.batchSize,
        n_batch=cli.nBatch,
        n_decoder_batches=cli.n_decoder_batches,
        ceb_out=cli.ceb_out,
        temperature=cli.temperature,
        enc_lr=cli.enc_lr,
        window=cli.window,
        time_offset=cli.time_offset,
        encoder_val_checkpoint=not cli.no_encoder_val_checkpoint,
        decoder_val_checkpoint=not cli.no_decoder_val_checkpoint,
        recipe=cli.recipe,
        adv=AdvConfig(
            enabled=adv_enabled,
            eps=cli.adv_eps,
            eps_mode=cli.adv_eps_mode,
            norm=cli.adv_norm,
            style=cli.adv_style,
            alpha=cli.adv_alpha,
        ),
    )


def config_as_dict(config: TrainConfig) -> dict[str, Any]:
    """Serialize for metrics.json / debugging (includes nested adv)."""
    return config.model_dump()
