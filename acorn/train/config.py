"""Train hyperparameters (single source of truth for time-bin defaults)."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from acorn.data.dataset_keys import validate_dataset_keys
from acorn.data.registry import DATASETS
from acorn.models.registry import DEFAULT_RECIPE
from acorn.utils.legacy import ADV_STYLES, normalize_adv_style

DEFAULT_DATASETS = ",".join(DATASETS)
N_BATCHES = 30000
N_DECODER_BATCHES = 30000


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and Torch (including CUDA when available).

    Parameters
    ----------
    seed : int
        RNG seed forwarded to ``random``, ``numpy.random``, and ``torch``.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AdvConfig(BaseModel):
    """Adversarial PGD settings for encoder contrastive training.

    Nested on :class:`TrainConfig` and :class:`SequenceTrainConfig` as
    ``adv``. Field ``description`` values are the source of truth for each
    hyperparameter. ``style`` is one of ``channel``, ``time_bin``, ``global``
    and ``oneshot``; the earlier names ``bin`` and ``cluster_pgd`` are still
    accepted and mapped to ``channel`` and ``time_bin``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = Field(
        default=True, description="Run encoder L2 PGD during contrastive training."
    )
    eps: float = Field(default=0.8, ge=0.0, description="PGD radius.")
    eps_mode: str = Field(
        default="fixed",
        description="fixed: use eps; min_dist_half: per-session 0.5 * nearest-neighbor L2 on seen-day train bins.",
    )
    norm: str = Field(default="l2", description="PGD ball norm.")
    style: str = Field(
        default="channel",
        description=(
            "Geometry of the l2 budget on a (neurons, time) window. "
            "channel: one ball per neuron over its time course. "
            "time_bin: one ball per time bin over neurons. "
            "global: one ball per sample. "
            "oneshot: random noise on the sphere (per time bin), no PGD loop. "
            "Legacy names bin and cluster_pgd map to channel and time_bin."
        ),
    )
    alpha: float | None = Field(
        default=None,
        gt=0.0,
        description="PGD step size. None selects the family default (eps/5 global, 2*eps/steps bin).",
    )
    steps: int = Field(default=10, ge=0, description="PGD inner steps.")

    @field_validator("style", mode="before")
    @classmethod
    def _validate_style(cls, v: object) -> object:
        if isinstance(v, str):
            v = normalize_adv_style(v)
            if v in ADV_STYLES:
                return v
        raise ValueError("style must be 'channel', 'time_bin', 'global', or 'oneshot'")


class TrainConfig(BaseModel):
    """Hyperparameters for time-bin (movement / EMG / position) training.

    One label vector per neural bin. :func:`acorn.runners.dispatch.train_model`
    runs a shared encoder, then per-session decoders. Defaults are the
    library values, not example-script overlays. ``dataset_keys`` is
    required; field descriptions document the rest.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_keys: list[str] = Field(description="Time-bin dataset registry keys for this run.")
    output_dir: str | None = Field(
        default=None,
        description="Ignored by core training (no run-directory writes). Examples may pass a path to save.",
    )
    seed: int = Field(default=42, description="RNG seed for Python, NumPy, and Torch.")
    device: str = Field(
        default="auto",
        pattern=r"^(auto|cpu|cuda)$",
        description="Device policy: auto, cpu, or cuda.",
    )
    offset: int = Field(default=4, description="Contrastive positive time offset.")
    batch_size: int = Field(default=256, gt=0, description="CEBRA loader batch size.")
    n_batch: int = Field(
        default=N_BATCHES,
        gt=0,
        description="Encoder training steps (library default; see the paper or examples/ for per-dataset values).",
    )
    n_decoder_batches: int = Field(
        default=N_DECODER_BATCHES,
        gt=0,
        description="Decoder training steps (library default).",
    )
    embedding_dim: int = Field(
        default=64,
        gt=0,
        validation_alias=AliasChoices("embedding_dim", "ceb_out"),
        description="Embedding dimension d (paper: 64).",
    )
    hidden_dim: int = Field(
        default=256,
        gt=0,
        validation_alias=AliasChoices("hidden_dim", "ceb_hidden"),
        description="Encoder hidden width.",
    )
    temperature: float = Field(default=0.4, gt=0.0, description="InfoNCE temperature.")
    enc_lr: float = Field(default=3e-5, gt=0.0, description="Encoder learning rate.")
    enc_optimizer: str = Field(default="AdamW", description="Encoder optimizer: AdamW or Adam.")
    enc_lr_decay: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="LinearLR final learning-rate factor; None disables the scheduler.",
    )
    enc_grad_clip: float | None = Field(
        default=None,
        gt=0.0,
        description="Encoder gradient norm clip; None disables clipping.",
    )
    window: int = Field(default=256, gt=0, description="Decoder embedding window length in bins.")
    time_offset: int = Field(
        default=4,
        description="CEBRA time_delta offset for behavior-guided contrastive sampling.",
    )
    encoder_val_checkpoint: bool = Field(
        default=True,
        description="Early-stop / best-checkpoint the encoder on validation InfoNCE.",
    )
    decoder_val_checkpoint: bool = Field(
        default=True,
        description="Early-stop / best-checkpoint each decoder on validation R².",
    )
    decoder_keep_best: bool = Field(
        default=False,
        description=(
            "If True, train each decoder once on the full training split and keep the weights "
            "with the best R² on that split, instead of searching the step count on a separate "
            "validation split and retraining from scratch."
        ),
    )
    recipe: str = Field(default=DEFAULT_RECIPE, description="Registered time-bin recipe name.")
    adv: AdvConfig = Field(
        default_factory=AdvConfig, description="Encoder adversarial PGD settings."
    )
    conditional: str | None = Field(
        default="time_delta",
        description=(
            "CEBRA loader conditional. time_delta uses behavior; time uses time "
            "contrastive. None omits the kwarg on sklearn CEBRA (Perich time)."
        ),
    )
    decoder_adv: str = Field(
        default="off",
        description=(
            "Post-hoc decoder training: off, oneshot (random noise on the embeddings), "
            "or pgd (adversarial attack on the embeddings, per-time-bin l2 ball)."
        ),
    )
    mlp_decoder: bool = Field(
        default=False,
        description="Fit TwoLayerMLP on frozen embeddings instead of the GRU decoder.",
    )
    full_session: bool = Field(
        default=False,
        description="Hippo-all: train and valid are the raw full trajectory, then independent z-score.",
    )
    assume_yes: bool = Field(
        default=False,
        description="Skip download confirmation prompts (Drive / Dryad).",
    )
    zscore: bool = Field(
        default=False,
        description="Z-score neuron spike rates per time bin.",
    )

    @field_validator("device", mode="before")
    @classmethod
    def _fold_device(cls, v: object) -> object:
        if not isinstance(v, str):
            return v
        folded = v.casefold()
        if folded == "cuda:0":
            return "cuda"
        return folded

    @field_validator("dataset_keys")
    @classmethod
    def _validate_dataset_keys(cls, v: list[str]) -> list[str]:
        return validate_dataset_keys(v, family="time_bin_aligned")

    @field_validator("conditional")
    @classmethod
    def _validate_conditional(cls, v: str | None) -> str | None:
        if v is None or v in {"time_delta", "time"}:
            return v
        raise ValueError("conditional must be 'time_delta', 'time', or None")

    @field_validator("enc_optimizer")
    @classmethod
    def _validate_enc_optimizer(cls, v: str) -> str:
        if v not in {"AdamW", "Adam"}:
            raise ValueError("enc_optimizer must be 'AdamW' or 'Adam'")
        return v

    @field_validator("decoder_adv")
    @classmethod
    def _validate_decoder_adv(cls, v: str) -> str:
        if v in {"off", "oneshot", "pgd"}:
            return v
        raise ValueError("decoder_adv must be 'off', 'oneshot', or 'pgd'")

    def to_legacy_dict(self) -> dict[str, Any]:
        """Flat dict with the key names the runner and encoder trainer read."""
        return {
            "dataset_keys": list(self.dataset_keys),
            "output_dir": self.output_dir,
            "offset": self.offset,
            "batchSize": self.batch_size,
            "nBatch": self.n_batch,
            "n_decoder_batches": self.n_decoder_batches,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "temperature": self.temperature,
            "enc_lr": self.enc_lr,
            "enc_optimizer": self.enc_optimizer,
            "enc_lr_decay": self.enc_lr_decay,
            "enc_grad_clip": self.enc_grad_clip,
            "adv": self.adv.enabled,
            "adv_eps": self.adv.eps,
            "adv_eps_mode": self.adv.eps_mode,
            "adv_norm": self.adv.norm,
            "adv_style": self.adv.style,
            "adv_alpha": self.adv.alpha,
            "adv_steps": self.adv.steps,
            "window": self.window,
            "seed": self.seed,
            "device": self.device,
            "time_offset": self.time_offset,
            "encoder_val_checkpoint": self.encoder_val_checkpoint,
            "decoder_val_checkpoint": self.decoder_val_checkpoint,
            "decoder_keep_best": self.decoder_keep_best,
            "recipe": self.recipe,
            "conditional": self.conditional,
            "decoder_adv": self.decoder_adv,
            "mlp_decoder": self.mlp_decoder,
            "full_session": self.full_session,
            "assume_yes": self.assume_yes,
            "zscore": self.zscore,
        }


def config_as_dict(config: TrainConfig) -> dict[str, Any]:
    """Serialize for debugging (includes nested adv)."""
    return config.model_dump()
