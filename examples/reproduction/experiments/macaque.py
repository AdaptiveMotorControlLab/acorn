"""Macaque motor experiments (CO-M, RT-M, IW-J, PG-P): ACORN, ACORN-RN, ACORN with the 10-bin
encoder and ACORN-Multi."""

from __future__ import annotations

from acorn import AdvConfig, TrainConfig

from . import MACAQUE_KEYS, MACAQUE_TRAIN_KW, OFFSET10_ITEMS, RN_ITEMS, Experiment

PAPER_MOTOR_STEPS = 30_000  # macaque encoder steps (single and multi)
PAPER_MOTOR_DECODER_STEPS = 30_000  # macaque decoder steps

# Paper overlay on top of the shared macaque settings.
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
# ACORN-RN: random l2 noise instead of PGD, in the encoder and the decoder fit.
MOTOR_RN_KW = {
    **_MOTOR_PAPER,
    "clb": False,
    "decoder_adv": "off",
    "random_l2_noise": True,
    "adv": AdvConfig(enabled=False, eps=0.5, style="channel"),
}
MOTOR_OFFSET10_KW = {**MOTOR_ACORN_KW, "recipe": "offset10_gru"}


def _motor(keys: list[str], overlay: dict):
    def build(seed: int) -> TrainConfig:
        return TrainConfig(dataset_keys=keys, seed=seed, **overlay)

    return build


MOTOR_DATASETS = {"co_m": "CO-M", "rt_m": "RT-M", "iw_j": "IW-J", "pg_p": "PG-P"}
MOTOR_SLUG = {"co_m": "com", "rt_m": "rtm", "iw_j": "iwj", "pg_p": "pgp"}
MOTOR_ITEMS = "R² per session, seen and unseen days"


def _experiments() -> tuple[Experiment, ...]:
    out: list[Experiment] = []
    for key in ("co_m", "rt_m", "iw_j", "pg_p"):
        name = MOTOR_DATASETS[key]
        slug = MOTOR_SLUG[key]
        for suffix, kw, label, what in (
            ("acorn", MOTOR_ACORN_KW, "ACORN", "PGD encoder and decoder, eps 0.5"),
            (
                "acorn-rn",
                MOTOR_RN_KW,
                "ACORN-RN",
                "random l2 noise instead of PGD, in the encoder and the decoder fit",
            ),
            (
                "acorn-offset10",
                MOTOR_OFFSET10_KW,
                "ACORN (10-bin encoder)",
                "10-bin receptive field instead of 36",
            ),
        ):
            out.append(
                Experiment(
                    id=f"macaque-{slug}-{suffix}",
                    family="motor",
                    title=f"{name} {label}",
                    paper_items=(
                        RN_ITEMS
                        if suffix == "acorn-rn"
                        else OFFSET10_ITEMS
                        if suffix == "acorn-offset10"
                        else MOTOR_ITEMS
                    ),
                    datasets=(key,),
                    build=_motor([key], kw),
                    summary=f"{label} on {name}: {what}.",
                    default_seed=42,
                )
            )
    out.append(
        Experiment(
            id="macaque-acorn-multi",
            family="motor",
            title="ACORN-Multi on all four motor datasets",
            paper_items=MOTOR_ITEMS,
            datasets=tuple(MACAQUE_KEYS),
            build=_motor(list(MACAQUE_KEYS), MOTOR_ACORN_KW),
            summary="ACORN-Multi: one encoder on CO-M, RT-M, IW-J and PG-P.",
            default_seed=42,
        )
    )
    return tuple(out)


EXPERIMENTS = _experiments()
