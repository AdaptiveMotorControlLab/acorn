"""Sequence-format training hyperparameters."""

from __future__ import annotations

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from acorn.data.dataset_keys import validate_dataset_keys
from acorn.models.registry import DEFAULT_SEQUENCE_RECIPE
from acorn.train.config import AdvConfig


class SequenceTrainConfig(BaseModel):
    """Hyperparameters for sequence (language decoding) training.

    Transcripts are shorter than the neural timeline.
    :func:`acorn.runners.dispatch.train_model` trains encoder and CTC
    decoder together. Default recipe is ``offset36_ctc``. ``dataset_keys``
    is required; field descriptions document the rest.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_keys: list[str] = Field(description="Sequence dataset registry keys for this run.")
    output_dir: str | None = Field(
        default=None,
        description="Ignored by core training (no run-directory writes). Examples may pass a path to save.",
    )
    recipe: str = Field(
        default=DEFAULT_SEQUENCE_RECIPE,
        description="Registered sequence recipe name.",
    )
    seed: int = Field(default=42, description="RNG seed for Python, NumPy, and Torch.")
    device: str = Field(
        default="auto",
        pattern=r"^(auto|cpu|cuda)$",
        description="Device policy: auto, cpu, or cuda.",
    )
    enc_lr: float = Field(default=0.02, gt=0.0, description="Joint CTC+InfoNCE Adam learning rate.")
    lr_end: float = Field(
        default=0.002,
        ge=0.0,
        description="LinearLR end learning rate over n_batch steps.",
    )
    n_batch: int = Field(default=20000, gt=0, description="Training steps (the paper uses 20000).")
    batch_size: int = Field(default=16, gt=0, description="Trial minibatch size.")
    kernel: int = Field(default=32, gt=0, description="Unfolder kernel width.")
    stride: int = Field(default=4, gt=0, description="Unfolder stride.")
    hidden_dim: int = Field(
        default=256,
        gt=0,
        validation_alias=AliasChoices("hidden_dim", "ceb_hidden"),
        description="Encoder hidden width.",
    )
    embedding_dim: int = Field(
        default=64,
        gt=0,
        validation_alias=AliasChoices("embedding_dim", "ceb_out"),
        description="Embedding dimension d (paper: 64).",
    )
    hidden: int = Field(default=1024, gt=0, description="CTC GRU hidden size.")
    layers: int = Field(default=5, gt=0, description="CTC GRU layer count.")
    dropout: float = Field(default=0.4, ge=0.0, lt=1.0, description="CTC GRU dropout.")
    bidir: bool = Field(default=True, description="Bidirectional CTC GRU.")
    offset: int = Field(default=4, description="InfoNCE positive time offset.")
    cont_batch: int = Field(default=1024, gt=0, description="InfoNCE triple count per step.")
    temperature: float = Field(default=0.4, gt=0.0, description="InfoNCE temperature.")
    adv: AdvConfig = Field(
        default_factory=AdvConfig, description="Encoder adversarial PGD settings."
    )
    validation_every: int = Field(
        default=50,
        gt=0,
        validation_alias=AliasChoices("validation_every", "periodic_eval_every"),
        description="Score the validation split (greedy CTC error rate) every N steps.",
    )
    checkpoint_selection: str = Field(
        default="best",
        description=(
            "Weights restored after training: best (lowest validation error rate) or "
            "last_periodic (state at the last validation step)."
        ),
    )
    assume_yes: bool = Field(
        default=False,
        description="Skip Dryad download confirmation prompts.",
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

    @field_validator("checkpoint_selection")
    @classmethod
    def _validate_checkpoint_selection(cls, v: str) -> str:
        if v not in {"best", "last_periodic"}:
            raise ValueError("checkpoint_selection must be 'best' or 'last_periodic'")
        return v

    @model_validator(mode="after")
    def _validate_sequence_adv_style(self):
        if self.adv.enabled and self.adv.style not in {"channel", "gaussian"}:
            raise ValueError(
                "sequence adversarial training supports adv.style 'channel' or 'gaussian'"
            )
        return self

    @field_validator("dataset_keys")
    @classmethod
    def _validate_dataset_keys(cls, v: list[str]) -> list[str]:
        return validate_dataset_keys(v, family="sequence")
