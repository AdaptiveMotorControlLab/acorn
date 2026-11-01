"""Train hyperparameters (single source of truth for time-bin defaults)."""

from __future__ import annotations

import random
from typing import Any, Literal

import numpy as np
import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

from acorn.data.dataset_keys import validate_dataset_keys
from acorn.data.registry import DATASETS
from acorn.models.registry import DEFAULT_RECIPE
from acorn.utils.validation import ENCODER_VAL_EVERY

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


#: Adversarial l2 geometries accepted by ``AdvConfig.style``.
ADV_STYLES: frozenset[str] = frozenset({"channel", "global", "gaussian", "oneshot", "time_bin"})


class AdvConfig(BaseModel):
    """Adversarial PGD settings for encoder contrastive training.

    Nested on :class:`TrainConfig` and :class:`SequenceTrainConfig` as
    ``adv``. Field ``description`` values are the source of truth for each
    hyperparameter. ``style`` is one of ``channel``, ``time_bin``, ``global``,
    ``oneshot`` and ``gaussian``; the earlier names ``bin`` and ``cluster_pgd`` are still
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
            "gaussian: one random step of radius eps per neuron, no PGD loop."
        ),
    )
    alpha: float | None = Field(
        default=None,
        gt=0.0,
        description="PGD step size. None selects the family default (eps/5 global, 2*eps/steps bin).",
    )
    steps: int = Field(default=10, ge=0, description="PGD inner steps.")
    cache_pos_neg: bool = Field(
        default=True,
        description=(
            "Encode the positive and negative windows once per PGD attack. "
            "False re-encodes them at every inner step."
        ),
    )

    @field_validator("style", mode="before")
    @classmethod
    def _validate_style(cls, v: object) -> object:
        if isinstance(v, str) and v in ADV_STYLES:
            return v
        raise ValueError("style must be 'channel', 'time_bin', 'global', 'oneshot', or 'gaussian'")


ETS_RECIPE = "offset36_gru_ets"
ETS_FIELDS = (
    "ets_chunk_len",
    "ets_n_chunks",
    "ets_n_triples",
    "ets_shuffle",
    "ets_positive",
)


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
        description="Embedding dimension d (paper: 64).",
    )
    hidden_dim: int = Field(
        default=256,
        gt=0,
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
    time_positive: Literal["forward", "both"] = Field(
        default="forward",
        description=(
            "Positive of time-contrastive sampling (conditional time): forward takes the bin "
            "time_offset steps after the reference; both takes a bin 1 to time_offset steps "
            "before or after it, clamped to the first and last bin."
        ),
    )
    encoder_val_checkpoint: bool = Field(
        default=True,
        description="Early-stop / best-checkpoint the encoder on validation InfoNCE.",
    )
    encoder_val_every: int = Field(
        default=ENCODER_VAL_EVERY,
        ge=1,
        description="Encoder validation / checkpoint interval in training steps.",
    )
    encoder_min_epochs: int | None = Field(
        default=None,
        ge=0,
        description="Minimum encoder steps before early stopping; None uses the schedule default.",
    )
    encoder_patience: int | None = Field(
        default=None,
        ge=1,
        description="Encoder early-stop patience; None uses the schedule default.",
    )
    ets_chunk_len: int = Field(
        default=128, gt=0, description="offset36_gru_ets: embeddings per encoded chunk."
    )
    ets_n_chunks: int = Field(
        default=16, gt=0, description="offset36_gru_ets: chunks encoded per step."
    )
    ets_n_triples: int | None = Field(
        default=None,
        gt=0,
        description="offset36_gru_ets: triples sampled per step; None uses batch_size.",
    )
    ets_shuffle: bool = Field(
        default=False,
        description=(
            "offset36_gru_ets: random phase and chunk order per epoch; False sweeps the timeline "
            "in order."
        ),
    )
    ets_positive: str = Field(
        default="auto",
        description="offset36_gru_ets positive sampling: auto, time, or time_delta.",
    )
    decoder_val_checkpoint: bool = Field(
        default=True,
        description="Early-stop / best-checkpoint each decoder on validation R².",
    )
    decoder_val_every: int | None = Field(
        default=None,
        ge=1,
        description="Decoder validation interval in epochs; None keeps the decoder's own cadence.",
    )
    decoder_min_epochs: int | None = Field(
        default=None,
        ge=0,
        description="Minimum decoder epochs before early stopping; None uses the schedule default.",
    )
    decoder_patience: int | None = Field(
        default=None,
        ge=1,
        description="Decoder early-stop patience; None uses the schedule default.",
    )
    decoder_amp_enabled: bool | None = Field(
        default=None,
        description="Run the decoder under autocast (True) or in fp32 (False); None keeps its default.",
    )
    decoder_score_window_batch_size: int | None = Field(
        default=None,
        ge=1,
        description="Windows per decoder forward call when scoring; None scores them in one call.",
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
    random_l2_noise: bool = Field(
        default=False,
        description=(
            "Replace encoder PGD by fixed-radius random l2 noise on the reference window only, "
            "followed by a single contrastive update; the GRU decoder fit then adds random l2 "
            "noise of radius 0.1 (one ball per window) to the embeddings. Requires "
            "adv.enabled=False, adv.style channel or global, a GRU decoder and decoder_adv='off'."
        ),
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
            "or pgd (adversarial attack on the embedding windows; by default one l2 ball per "
            "time bin over the embedding axis, see decoder_adv_style)."
        ),
    )
    decoder_adv_style: str | None = Field(
        default=None,
        description=(
            "Geometry of the pgd decoder attack (requires decoder_adv='pgd'): channel (one ball "
            "per time bin over the embedding axis) or global (one ball per window); "
            "None keeps channel."
        ),
    )
    decoder_adv_final_grad_clip: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Gradient-norm clip on the final decoder adversarial update "
            "(requires decoder_adv='pgd'); None disables it."
        ),
    )
    decoder_adv_val_schedule: bool = Field(
        default=False,
        description=(
            "Fit the pgd decoder with the shared validation / retrain schedule instead of "
            "the fixed half-step loop (requires decoder_adv='pgd')."
        ),
    )
    decoder_force_packing: bool | None = Field(
        default=None,
        description="Run full-length decoder windows through the packed GRU path; None keeps its default.",
    )
    mlp_decoder: bool = Field(
        default=False,
        description="Fit TwoLayerMLP on frozen embeddings instead of the GRU decoder.",
    )
    full_session: bool = Field(
        default=False,
        description="Hippo-all: train and valid are the raw full trajectory.",
    )
    assume_yes: bool = Field(
        default=False,
        description="Skip download confirmation prompts (Drive / Dryad).",
    )
    clb: bool = Field(
        default=False,
        description="Set clb.",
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

    @field_validator("ets_positive")
    @classmethod
    def _validate_ets_positive(cls, v: str) -> str:
        if v in {"auto", "time", "time_delta"}:
            return v
        raise ValueError("ets_positive must be 'auto', 'time', or 'time_delta'")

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

    @field_validator("decoder_adv_style", mode="before")
    @classmethod
    def _validate_decoder_adv_style(cls, v: object) -> object:
        if v is None:
            return v
        if isinstance(v, str) and v in {"channel", "global"}:
            return v
        raise ValueError("decoder_adv_style must be 'channel', 'global', or None")

    @model_validator(mode="after")
    def _validate_decoder_knobs(self):
        if self.decoder_adv != "pgd":
            pgd_only = {
                "decoder_adv_style": self.decoder_adv_style is not None,
                "decoder_adv_final_grad_clip": self.decoder_adv_final_grad_clip is not None,
                "decoder_adv_val_schedule": self.decoder_adv_val_schedule,
            }
            set_ = [k for k, v in pgd_only.items() if v]
            if set_:
                raise ValueError(f"{', '.join(set_)} only apply with decoder_adv='pgd'")
        if self.mlp_decoder:
            gru_only = {
                "decoder_val_every": self.decoder_val_every is not None,
                "decoder_min_epochs": self.decoder_min_epochs is not None,
                "decoder_patience": self.decoder_patience is not None,
                "decoder_amp_enabled": self.decoder_amp_enabled is not None,
                "decoder_score_window_batch_size": self.decoder_score_window_batch_size is not None,
                "decoder_force_packing": self.decoder_force_packing is not None,
                "decoder_adv_style": self.decoder_adv_style is not None,
                "decoder_adv_final_grad_clip": self.decoder_adv_final_grad_clip is not None,
                "decoder_adv_val_schedule": self.decoder_adv_val_schedule,
            }
            set_ = [k for k, v in gru_only.items() if v]
            if set_:
                raise ValueError(
                    f"{', '.join(set_)} apply to the GRU decoder, not mlp_decoder=True"
                )
        return self

    @model_validator(mode="after")
    def _validate_time_positive(self):
        if self.time_positive != "forward" and self.conditional == "time_delta":
            raise ValueError("time_positive applies to time-contrastive sampling, not time_delta")
        return self

    @model_validator(mode="after")
    def _validate_noise_mode(self):
        if not self.random_l2_noise:
            return self
        if self.adv.enabled:
            raise ValueError("random_l2_noise requires adv.enabled=False")
        if self.mlp_decoder:
            raise ValueError("random_l2_noise is not supported with mlp_decoder=True")
        if self.adv.style not in {"channel", "global"}:
            raise ValueError("random_l2_noise requires adv.style 'channel' or 'global'")
        if self.decoder_adv != "off":
            raise ValueError("random_l2_noise requires decoder_adv='off'")
        return self

    @model_serializer(mode="wrap")
    def _omit_inactive_ets(self, handler):
        """Leave ``ets_*`` knobs at their defaults out of dumps of other recipes."""
        data = handler(self)
        if self.recipe != ETS_RECIPE:
            for name in ETS_FIELDS:
                if name in data and getattr(self, name) == type(self).model_fields[name].default:
                    del data[name]
        return data

    def to_legacy_dict(self) -> dict[str, Any]:
        """Flat dict with the key names the runner and encoder trainer read."""
        legacy = {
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
            "adv_cache_pos_neg": self.adv.cache_pos_neg,
            "random_l2_noise": self.random_l2_noise,
            "window": self.window,
            "seed": self.seed,
            "device": self.device,
            "time_offset": self.time_offset,
            "time_positive": self.time_positive,
            "encoder_val_checkpoint": self.encoder_val_checkpoint,
            "encoder_val_every": self.encoder_val_every,
            "encoder_min_epochs": self.encoder_min_epochs,
            "encoder_patience": self.encoder_patience,
            "decoder_val_checkpoint": self.decoder_val_checkpoint,
            "decoder_val_every": self.decoder_val_every,
            "decoder_min_epochs": self.decoder_min_epochs,
            "decoder_patience": self.decoder_patience,
            "decoder_amp_enabled": self.decoder_amp_enabled,
            "decoder_score_window_batch_size": self.decoder_score_window_batch_size,
            "decoder_keep_best": self.decoder_keep_best,
            "recipe": self.recipe,
            "conditional": self.conditional,
            "decoder_adv": self.decoder_adv,
            "decoder_adv_style": self.decoder_adv_style,
            "decoder_adv_final_grad_clip": self.decoder_adv_final_grad_clip,
            "decoder_adv_val_schedule": self.decoder_adv_val_schedule,
            "decoder_force_packing": self.decoder_force_packing,
            "mlp_decoder": self.mlp_decoder,
            "full_session": self.full_session,
            "assume_yes": self.assume_yes,
            "clb": self.clb,
        }
        if self.recipe == ETS_RECIPE:
            legacy.update({name: getattr(self, name) for name in ETS_FIELDS})
        return legacy


def config_as_dict(config: TrainConfig) -> dict[str, Any]:
    """Serialize for debugging (includes nested adv)."""
    return config.model_dump()
