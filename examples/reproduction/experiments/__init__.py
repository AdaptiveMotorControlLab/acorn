"""The paper's experiments as data: one registry of experiments.

Each :class:`Experiment` carries an id (paper naming, kebab-case), a one-line summary, the paper
items it reproduces, the datasets it trains on, and ``build(seed)``, which returns the
``TrainConfig`` or ``SequenceTrainConfig`` that :func:`acorn.train_model` runs. Only the public
``acorn`` API is used. The values here are the full training schedules of each experiment.

The experiments of each family live in ``language.py``, ``macaque.py`` and ``perich.py``; this
module defines the shared types and settings and assembles the registry.

Run an experiment with ``python examples/reproduction/run.py run <id>``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from acorn import AdvConfig, SequenceTrainConfig, TrainConfig
from acorn.data.groups.perich import PERICH_SPECS

# ---------------------------------------------------------------------------
# Shared dataset keys and training settings
# ---------------------------------------------------------------------------
PERICH_KEYS = list(PERICH_SPECS)
MACAQUE_KEYS = ["iw_j", "co_m", "rt_m", "pg_p"]
SEQUENCE_KEYS = ["speech24", "nlp10", "nlp21", "speech45"]
MACAQUE_TRAIN_KW = {
    "recipe": "offset36_gru",
    "enc_optimizer": "Adam",
    "enc_lr": 0.02,
    "enc_lr_decay": 0.1,
    "enc_grad_clip": 5.0,
    "batch_size": 1024,
    "n_decoder_batches": 2500,
    "hidden_dim": 256,
    "embedding_dim": 64,
    "offset": 4,
    "time_offset": 4,
    "window": 256,
    "encoder_val_checkpoint": True,
    "decoder_val_checkpoint": False,
    "decoder_adv": "off",
    "decoder_keep_best": True,
    "clb": True,
    "adv": AdvConfig(enabled=True, eps=0.5, style="channel"),
    "device": "auto",
}

RN_ITEMS = "the ACORN-RN ablation"
OFFSET10_ITEMS = "the 10-bin encoder ablation"

# Fields that ``--steps-scale`` multiplies.
STEP_FIELDS = ("n_batch", "n_decoder_batches")

Config = TrainConfig | SequenceTrainConfig


@dataclass(frozen=True)
class Experiment:
    id: str
    family: str  # "language" | "motor" | "perich"
    title: str
    paper_items: str
    datasets: tuple[str, ...]
    build: Callable[[int], Config]
    summary: str = ""
    default_seed: int = 0
    sessions: tuple[str, ...] = ()  # Perich sessions ``--session`` may pick; empty: not offered
    build_session: Callable[[int, str], Config] | None = None  # build(seed, session)

    def build_for(self, seed: int, session: str | None = None) -> Config:
        """The config at ``seed``; with ``session``, trained on that Perich session."""
        if session is None:
            return self.build(seed)
        if session not in self.sessions or self.build_session is None:
            raise ValueError(f"{self.id} does not train on session {session!r}")
        return self.build_session(seed, session)

    @property
    def kind(self) -> str:
        return "sequence" if self.family == "language" else "time-bin"


# The family modules import the names above, so they are imported after them.
from . import language, macaque, perich  # noqa: E402
from .language import LANGUAGE_ITEMS, PAPER_LANGUAGE_STEPS  # noqa: E402
from .macaque import (  # noqa: E402
    MOTOR_ITEMS,
    PAPER_MOTOR_DECODER_STEPS,
    PAPER_MOTOR_STEPS,
)
from .perich import (  # noqa: E402
    PAPER_PERICH_MULTI_STEPS,
    PERICH_ACORN_STEPS,
    PERICH_DECODER_STEPS,
    PERICH_ITEMS,
)

EXPERIMENTS: dict[str, Experiment] = {
    r.id: r for r in (*language.EXPERIMENTS, *macaque.EXPERIMENTS, *perich.EXPERIMENTS)
}

EXPERIMENT_FILE = "experiment.json"
"""Written next to a saved run (experiment id, seed, step scale, session if chosen) so ``eval`` can rebuild it."""

FAMILIES = {
    "language": f"Language decoding (CTC): {LANGUAGE_ITEMS}; also {RN_ITEMS} and {OFFSET10_ITEMS}",
    "motor": (
        f"Zero-shot motor decoding (macaque): {MOTOR_ITEMS}; also {RN_ITEMS} and {OFFSET10_ITEMS}"
    ),
    "perich": f"Robustness on Perich: {PERICH_ITEMS}",
}
"""One header line per family: its paper items, as ``run.py list`` prints them."""


def ids(family: str | None = None) -> list[str]:
    return [r.id for r in EXPERIMENTS.values() if family in (None, r.family)]


def get(experiment_id: str) -> Experiment:
    try:
        return EXPERIMENTS[experiment_id]
    except KeyError:
        raise KeyError(
            f"unknown experiment {experiment_id!r}; run `run.py list` to see the catalog"
        ) from None


def session_ids() -> list[str]:
    """The experiments that take ``--session``."""
    return [r.id for r in EXPERIMENTS.values() if r.sessions]


def by_family() -> dict[str, list[Experiment]]:
    return {f: [r for r in EXPERIMENTS.values() if r.family == f] for f in FAMILIES}


def scale_steps(cfg: Config, scale: float) -> Config:
    """Multiply the step-count fields by ``scale`` (at least 1 step each)."""
    if scale == 1.0:
        return cfg
    update = {
        name: max(1, round(getattr(cfg, name) * scale))
        for name in STEP_FIELDS
        if hasattr(cfg, name)
    }
    return cfg.model_copy(update=update)


__all__ = [
    "EXPERIMENTS",
    "EXPERIMENT_FILE",
    "FAMILIES",
    "LANGUAGE_ITEMS",
    "MACAQUE_KEYS",
    "MACAQUE_TRAIN_KW",
    "MOTOR_ITEMS",
    "PAPER_LANGUAGE_STEPS",
    "PAPER_MOTOR_DECODER_STEPS",
    "PAPER_MOTOR_STEPS",
    "PAPER_PERICH_MULTI_STEPS",
    "PERICH_ACORN_STEPS",
    "PERICH_DECODER_STEPS",
    "PERICH_ITEMS",
    "PERICH_KEYS",
    "OFFSET10_ITEMS",
    "RN_ITEMS",
    "SEQUENCE_KEYS",
    "STEP_FIELDS",
    "Config",
    "Experiment",
    "by_family",
    "get",
    "ids",
    "scale_steps",
    "session_ids",
]
