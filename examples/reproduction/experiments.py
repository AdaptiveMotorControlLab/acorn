"""The paper's experiments as data: one registry of experiments.

Each :class:`Experiment` carries an id (paper naming, kebab-case), a one-line summary, the paper
items it reproduces, the datasets it trains on, and ``build(seed)``, which returns the
``TrainConfig`` or ``SequenceTrainConfig`` that :func:`acorn.train_model` runs. Only the public
``acorn`` API is used. The values here are the full training schedules of each experiment; the quick scripts in
``examples/*.py`` and the notebooks use lighter ones.

Run an experiment with ``python examples/reproduction/run.py run <id>``.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# ``examples/`` is not a package: put it on sys.path to import ``_common.py``, as the scripts do.
# (run.py and evaluate.py import this module first, so they need no path edit of their own.)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _common import (  # noqa: E402
    MACAQUE_KEYS,
    MACAQUE_TRAIN_KW,
    PERICH_KEYS,
    SEQUENCE_KEYS,
)

from acorn import AdvConfig, SequenceTrainConfig, TrainConfig  # noqa: E402

# ---------------------------------------------------------------------------
# Paper schedules
# ---------------------------------------------------------------------------
PAPER_LANGUAGE_STEPS = 20_000  # encoder steps, every language experiment
PAPER_MOTOR_STEPS = 30_000  # macaque encoder steps (single and multi)
PAPER_MOTOR_DECODER_STEPS = 30_000  # macaque decoder steps
PAPER_PERICH_MULTI_STEPS = 40_000  # Perich multi-session encoder steps
PERICH_ACORN_STEPS = 2_500  # Perich single-session, adversarial encoder
PERICH_CEBRA_STEPS = 5_000  # Perich single-session, clean encoder
PERICH_DECODER_STEPS = 2_500

PAPER_SEEDS = {
    "language": (0, 1, 2, 3, 4),
    "motor": tuple(range(42, 52)),
    "perich": (0, 1, 2, 3, 4),
}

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

    @property
    def kind(self) -> str:
        return "sequence" if self.family == "language" else "time-bin"


# ---------------------------------------------------------------------------
# Language (CTC): ACORN, CEBRA (adversarial off), ACORN-RN (Gaussian noise), ACORN-Multi
# ---------------------------------------------------------------------------
RN_ITEMS = "Table 1"
ABLATION = "Ablation"
LANGUAGE_ITEMS = "Figure 2, Table 12, Figures 7 to 9"
LANGUAGE_FIG3 = "Figures 2 and 3, Table 12, Figures 7 to 9"
LANGUAGE_NAMES = {
    "nlp10": "NLP10",
    "nlp21": "NLP21",
    "speech24": "Speech24",
    "speech45": "Speech45",
}


def _language(keys: list[str], adv: AdvConfig, validation_every: int):
    def build(seed: int) -> SequenceTrainConfig:
        return SequenceTrainConfig(
            dataset_keys=keys,
            recipe="offset36_ctc",
            n_batch=PAPER_LANGUAGE_STEPS,
            batch_size=16,
            hidden=1024,
            layers=5,
            bidir=True,
            offset=4,
            kernel=32,
            stride=4,
            cont_batch=1024,
            enc_lr=0.02,
            adv=adv,
            validation_every=validation_every,
            checkpoint_selection="last_periodic",
            device="auto",
            seed=seed,
        )

    return build


_ACORN_ADV = AdvConfig(enabled=True, eps=0.8, style="channel")
_CEBRA_ADV = AdvConfig(enabled=False, eps=0.8, style="channel")
_RN_ADV = AdvConfig(enabled=True, eps=0.8, style="gaussian")

# ---------------------------------------------------------------------------
# Motor (time-bin GRU): paper overlay on top of the shared macaque settings
# ---------------------------------------------------------------------------
_MOTOR_PAPER = {
    **MACAQUE_TRAIN_KW,
    "n_batch": PAPER_MOTOR_STEPS,
    "n_decoder_batches": PAPER_MOTOR_DECODER_STEPS,
    "encoder_val_every": 1,
    "encoder_min_epochs": 10_000,
    "encoder_patience": 2_000,
    "decoder_val_checkpoint": True,
    "decoder_val_every": 1,
    "decoder_min_epochs": 10_000,
    "decoder_patience": 2_000,
    "decoder_amp_enabled": False,
    "decoder_score_window_batch_size": 1,
    "decoder_force_packing": True,
    "decoder_keep_best": False,
}
MOTOR_ACORN_KW = {
    **_MOTOR_PAPER,
    "decoder_adv": "pgd",
    "decoder_adv_style": "global",
    "decoder_adv_final_grad_clip": 1.0,
    "decoder_adv_val_schedule": True,
    "adv": AdvConfig(enabled=True, eps=0.5, style="channel", cache_pos_neg=False),
}
# ACORN-RN: random l2 noise on the same ball instead of PGD; no z-score, clean decoder fit.
MOTOR_RN_KW = {
    **_MOTOR_PAPER,
    "zscore": False,
    "decoder_adv": "off",
    "random_l2_noise": True,
    "adv": AdvConfig(enabled=False, eps=0.5, style="channel"),
}


def _motor(keys: list[str], overlay: dict):
    def build(seed: int) -> TrainConfig:
        return TrainConfig(dataset_keys=keys, seed=seed, **overlay)

    return build


MOTOR_DATASETS = {"co_m": "CO-M", "rt_m": "RT-M", "iw_j": "IW-J", "pg_p": "PG-P"}
MOTOR_SLUG = {"co_m": "com", "rt_m": "rtm", "iw_j": "iwj", "pg_p": "pgp"}
MOTOR_ITEMS = "Figure 4, Table 13"

# ---------------------------------------------------------------------------
# Perich (time-bin GRU)
# ---------------------------------------------------------------------------
PERICH_ITEMS = "Figures 5 and 10, Tables 14 to 16"
_PERICH_SESSION = {
    "recipe": "offset36_cebra",
    "enc_lr": 3e-4,
    "batch_size": 2048,
    "n_decoder_batches": PERICH_DECODER_STEPS,
    "hidden_dim": 512,
    "embedding_dim": 64,
    "offset": 4,
    "time_offset": 4,
    "window": 512,
    "encoder_val_checkpoint": False,
    "decoder_val_checkpoint": False,
    "device": "auto",
}
_PERICH_MULTI = {
    "recipe": "offset36_gru",
    "enc_lr": 1e-4,
    "batch_size": 2048,
    "n_batch": PAPER_PERICH_MULTI_STEPS,
    "n_decoder_batches": PERICH_DECODER_STEPS,
    "embedding_dim": 64,
    "offset": 4,
    "time_offset": 4,
    "window": 512,
    "encoder_val_checkpoint": False,
    "decoder_val_checkpoint": False,
    "zscore": True,
    "device": "auto",
}
_TB = "time_bin"

# kwargs per Perich experiment; each is TrainConfig(dataset_keys=..., seed=..., **kw)
_PERICH_KW = {
    "perich-acorn": {
        **_PERICH_SESSION,
        "n_batch": PERICH_ACORN_STEPS,
        "conditional": "time_delta",
        "decoder_adv": "pgd",
        "decoder_adv_val_schedule": True,
        "adv": AdvConfig(enabled=True, eps=0.5, style=_TB),
    },
    "perich-cebra": {
        **_PERICH_SESSION,
        "n_batch": PERICH_CEBRA_STEPS,
        "conditional": "time_delta",
        "decoder_adv": "off",
        "mlp_decoder": True,
        "adv": AdvConfig(enabled=False, eps=0.5, style=_TB),
    },
    "perich-acorn-selfsup": {
        **_PERICH_SESSION,
        "n_batch": PERICH_ACORN_STEPS,
        "hidden_dim": 64,
        "offset": 1,
        "time_offset": 1,
        "conditional": None,
        "decoder_adv": "pgd",
        "decoder_adv_val_schedule": True,
        "zscore": True,
        "adv": AdvConfig(enabled=True, eps=0.5, style=_TB),
    },
    "perich-cebra-selfsup": {
        **_PERICH_SESSION,
        "n_batch": PERICH_CEBRA_STEPS,
        "conditional": None,
        "decoder_adv": "off",
        "mlp_decoder": True,
        "adv": AdvConfig(enabled=False, eps=0.5, style=_TB),
    },
    "perich-acorn-multi": {
        **_PERICH_MULTI,
        "hidden_dim": 512,
        "conditional": "time_delta",
        "decoder_adv": "pgd",
        "decoder_adv_val_schedule": True,
        "decoder_keep_best": False,
        "adv": AdvConfig(enabled=True, eps=0.5, style=_TB),
    },
    "perich-acorn-multi-supervised": {
        **_PERICH_MULTI,
        "hidden_dim": 256,
        "conditional": "time_delta",
        "decoder_adv": "off",
        "adv": AdvConfig(enabled=True, eps=0.5, style=_TB),
    },
    "perich-acorn-multi-selfsup": {
        **_PERICH_MULTI,
        "hidden_dim": 64,
        "offset": 1,
        "time_offset": 1,
        "conditional": "time",
        "decoder_adv": "pgd",
        "decoder_adv_val_schedule": True,
        "adv": AdvConfig(enabled=True, eps=0.5, style=_TB),
    },
    "perich-acorn-multi-rn": {
        **_PERICH_MULTI,
        "hidden_dim": 512,
        "conditional": "time_delta",
        "decoder_adv": "oneshot",
        "adv": AdvConfig(enabled=True, eps=0.5, style="oneshot"),
    },
}
_PERICH_ONE = ["perich_co_c_1"]
_PERICH_ABLATIONS = ("perich-acorn-multi-supervised", "perich-acorn-multi-rn")
_PERICH_META = {
    "perich-acorn": (
        "ACORN on one Perich session",
        "ACORN on CO-C 1: behaviour-guided encoder with the adversarial term, PGD decoder fit.",
        _PERICH_ONE,
    ),
    "perich-cebra": (
        "CEBRA on one Perich session",
        "CEBRA on CO-C 1: behaviour-guided clean encoder, MLP decoder.",
        _PERICH_ONE,
    ),
    "perich-acorn-selfsup": (
        "ACORN (SSL) on one Perich session",
        "ACORN (SSL) on CO-C 1: time-contrastive encoder with the adversarial term, PGD decoder.",
        _PERICH_ONE,
    ),
    "perich-cebra-selfsup": (
        "CEBRA (SSL) on one Perich session",
        "CEBRA (SSL) on CO-C 1: time-contrastive clean encoder, MLP decoder.",
        _PERICH_ONE,
    ),
    "perich-acorn-multi": (
        "ACORN-Multi on all Perich sessions",
        "ACORN-Multi: one encoder on all 111 Perich sessions, decoder fitted on PGD embeddings.",
        PERICH_KEYS,
    ),
    "perich-acorn-multi-selfsup": (
        "ACORN-Multi (SSL) on all Perich sessions",
        "ACORN-Multi (SSL): all 111 sessions with the time-contrastive encoder.",
        PERICH_KEYS,
    ),
    "perich-acorn-multi-supervised": (
        "ACORN-Multi with a clean decoder fit (ablation)",
        "All 111 sessions; adversarial encoder, decoder fitted on clean embeddings.",
        PERICH_KEYS,
    ),
    "perich-acorn-multi-rn": (
        "ACORN-RN on all Perich sessions (ablation)",
        "All 111 sessions; one-shot random noise on the l2 ball in encoder and decoder.",
        PERICH_KEYS,
    ),
}


def _perich(keys: list[str], kw: dict):
    def build(seed: int) -> TrainConfig:
        return TrainConfig(dataset_keys=list(keys), seed=seed, **kw)

    return build


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def _registry() -> dict[str, Experiment]:
    out: list[Experiment] = []

    for key in ("nlp10", "nlp21", "speech24", "speech45"):
        name = LANGUAGE_NAMES[key]
        for suffix, adv, label, what in (
            ("acorn", _ACORN_ADV, "ACORN", "adversarial encoder (channel PGD, eps 0.8)"),
            ("cebra", _CEBRA_ADV, "CEBRA", "the same model without the adversarial term"),
            ("acorn-rn", _RN_ADV, "ACORN-RN", "Gaussian noise on the same l2 ball, no PGD loop"),
        ):
            out.append(
                Experiment(
                    id=f"{key}-{suffix}",
                    family="language",
                    title=f"{name} {label}",
                    paper_items=(
                        RN_ITEMS
                        if suffix == "acorn-rn"
                        else LANGUAGE_FIG3
                        if key in ("nlp21", "speech45")
                        else LANGUAGE_ITEMS
                    ),
                    datasets=(key,),
                    build=_language([key], adv, 150),
                    summary=f"{label} on {name}: {what}.",
                )
            )
    for rid, adv, title, items, what in (
        (
            "language-acorn-multi",
            _ACORN_ADV,
            "ACORN-Multi on all four language datasets",
            LANGUAGE_ITEMS,
            "ACORN-Multi: one encoder",
        ),
        (
            "language-cebra-multi",
            _CEBRA_ADV,
            "CEBRA on all four language datasets (ablation)",
            ABLATION,
            "CEBRA: the same encoder without the adversarial term",
        ),
    ):
        out.append(
            Experiment(
                id=rid,
                family="language",
                title=title,
                paper_items=items,
                datasets=tuple(SEQUENCE_KEYS),
                build=_language(list(SEQUENCE_KEYS), adv, 50),
                summary=f"{what}, on NLP10, NLP21, Speech24 and Speech45.",
            )
        )

    for key in ("co_m", "rt_m", "iw_j", "pg_p"):
        name = MOTOR_DATASETS[key]
        for suffix, kw, label, what in (
            ("acorn", MOTOR_ACORN_KW, "ACORN", "PGD encoder and decoder, eps 0.5"),
            (
                "acorn-rn",
                MOTOR_RN_KW,
                "ACORN-RN",
                "random l2 noise instead of PGD, clean decoder fit",
            ),
        ):
            out.append(
                Experiment(
                    id=f"macaque-{MOTOR_SLUG[key]}-{suffix}",
                    family="motor",
                    title=f"{name} {label}",
                    paper_items=RN_ITEMS if suffix == "acorn-rn" else MOTOR_ITEMS,
                    datasets=(key,),
                    build=_motor([key], kw),
                    summary=f"{label} on {name}: {what}.",
                    default_seed=42,
                )
            )
    for rid, kw, title, items, what in (
        (
            "macaque-acorn-multi",
            MOTOR_ACORN_KW,
            "ACORN-Multi on all four motor datasets",
            MOTOR_ITEMS,
            "ACORN-Multi: one encoder on CO-M, RT-M, IW-J and PG-P",
        ),
        (
            "macaque-acorn-multi-rn",
            MOTOR_RN_KW,
            "ACORN-RN on all four motor datasets (ablation)",
            ABLATION,
            "ACORN-RN: one encoder on CO-M, RT-M, IW-J and PG-P",
        ),
    ):
        out.append(
            Experiment(
                id=rid,
                family="motor",
                title=title,
                paper_items=items,
                datasets=tuple(MACAQUE_KEYS),
                build=_motor(list(MACAQUE_KEYS), kw),
                summary=f"{what}.",
                default_seed=42,
            )
        )

    for rid, (title, summary, keys) in _PERICH_META.items():
        out.append(
            Experiment(
                id=rid,
                family="perich",
                title=title,
                paper_items=ABLATION if rid in _PERICH_ABLATIONS else PERICH_ITEMS,
                datasets=tuple(keys),
                build=_perich(keys, _PERICH_KW[rid]),
                summary=summary,
                default_seed=42 if rid in ("perich-cebra", "perich-cebra-selfsup") else 0,
            )
        )
    return {r.id: r for r in out}


EXPERIMENTS = _registry()
FAMILIES = ("language", "motor", "perich")


EXPERIMENT_FILE = "experiment.json"
"""Written next to a saved run (experiment id, seed, step scale) so ``eval`` can rebuild it."""

FAMILIES = {
    "language": f"Language decoding (CTC): {LANGUAGE_ITEMS}; ACORN-RN: {RN_ITEMS}",
    "motor": f"Zero-shot motor decoding (macaque): {MOTOR_ITEMS}; ACORN-RN: {RN_ITEMS}",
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
