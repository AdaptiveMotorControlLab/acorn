"""Perich experiments: single-session ACORN (CO-C 1 by default, any session with ``--session``) and ACORN-Multi on all 111 sessions."""

from __future__ import annotations

from acorn import AdvConfig, TrainConfig

from . import PERICH_KEYS, Experiment

PAPER_PERICH_MULTI_STEPS = 40_000  # Perich multi-session encoder steps
PERICH_ACORN_STEPS = 2_500  # Perich single-session encoder
PERICH_DECODER_STEPS = 2_500

PERICH_ITEMS = (
    "R² on clean, Gaussian-noise and PGD inputs, plus the noise- and attack-strength sweeps"
)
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
    "clb": True,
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
        "clb": True,
        "adv": AdvConfig(enabled=True, eps=0.5, style=_TB),
    },
    "perich-acorn-selfsup": {
        **_PERICH_SESSION,
        "n_batch": PERICH_ACORN_STEPS,
        "hidden_dim": 64,
        "offset": 1,
        "time_offset": 1,
        "time_positive": "both",
        "conditional": None,
        "decoder_adv": "pgd",
        "decoder_adv_val_schedule": True,
        "clb": True,
        "adv": AdvConfig(enabled=True, eps=0.5, style=_TB),
    },
    "perich-acorn-multi": {
        **_PERICH_MULTI,
        "hidden_dim": 512,
        "conditional": "time_delta",
        "decoder_adv": "pgd",
        "decoder_adv_val_schedule": True,
        "decoder_keep_best": False,
        "adv": AdvConfig(enabled=True, eps=0.5, style=_TB, cache_pos_neg=False),
    },
    "perich-acorn-multi-selfsup": {
        **_PERICH_MULTI,
        "hidden_dim": 64,
        "offset": 1,
        "time_offset": 1,
        "time_positive": "both",
        "conditional": "time",
        "decoder_adv": "pgd",
        "decoder_adv_val_schedule": True,
        "adv": AdvConfig(enabled=True, eps=0.5, style=_TB, cache_pos_neg=False),
    },
}
_PERICH_ONE = ["perich_co_c_1"]
_PERICH_META = {
    "perich-acorn": (
        "ACORN on one Perich session",
        "ACORN on one Perich session (CO-C 1 by default; --session picks another): "
        "behaviour-guided encoder with the adversarial term, PGD decoder fit.",
        _PERICH_ONE,
    ),
    "perich-acorn-selfsup": (
        "ACORN (SSL) on one Perich session",
        "ACORN (SSL) on one Perich session (CO-C 1 by default; --session picks another): "
        "time-contrastive encoder with the adversarial term, PGD decoder.",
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
}


def _perich(keys: list[str], kw: dict):
    def build(seed: int) -> TrainConfig:
        return TrainConfig(dataset_keys=list(keys), seed=seed, **kw)

    return build


def _perich_session(kw: dict):
    def build(seed: int, session: str) -> TrainConfig:
        return TrainConfig(dataset_keys=[session], seed=seed, **kw)

    return build


EXPERIMENTS = tuple(
    Experiment(
        id=rid,
        family="perich",
        title=title,
        paper_items=PERICH_ITEMS,
        datasets=tuple(keys),
        build=_perich(keys, _PERICH_KW[rid]),
        summary=summary,
        default_seed=0,
        sessions=tuple(PERICH_KEYS) if keys is _PERICH_ONE else (),
        build_session=_perich_session(_PERICH_KW[rid]) if keys is _PERICH_ONE else None,
    )
    for rid, (title, summary, keys) in _PERICH_META.items()
)
