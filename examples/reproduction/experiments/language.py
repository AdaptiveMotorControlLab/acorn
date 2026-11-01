"""Language (CTC) experiments: ACORN, ACORN-RN (Gaussian noise), ACORN with the 10-bin encoder
and ACORN-Multi."""

from __future__ import annotations

from acorn import AdvConfig, SequenceTrainConfig

from . import OFFSET10_ITEMS, RN_ITEMS, SEQUENCE_KEYS, Experiment

PAPER_LANGUAGE_STEPS = 20_000  # encoder steps, every language experiment

LANGUAGE_ITEMS = "error before and after the language model, seen and unseen days"
LANGUAGE_WITH_EXAMPLES = LANGUAGE_ITEMS + ", example decoded sentences"
LANGUAGE_NAMES = {
    "nlp10": "NLP10",
    "nlp21": "NLP21",
    "speech24": "Speech24",
    "speech45": "Speech45",
}


def _language(keys: list[str], adv: AdvConfig, validation_every: int, recipe: str = "offset36_ctc"):
    def build(seed: int) -> SequenceTrainConfig:
        return SequenceTrainConfig(
            dataset_keys=keys,
            recipe=recipe,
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
_RN_ADV = AdvConfig(enabled=True, eps=0.8, style="gaussian")


def _experiments() -> tuple[Experiment, ...]:
    out: list[Experiment] = []
    for key in ("nlp10", "nlp21", "speech24", "speech45"):
        name = LANGUAGE_NAMES[key]
        for suffix, adv, recipe, label, what in (
            (
                "acorn",
                _ACORN_ADV,
                "offset36_ctc",
                "ACORN",
                "adversarial encoder (channel PGD, eps 0.8)",
            ),
            (
                "acorn-rn",
                _RN_ADV,
                "offset36_ctc",
                "ACORN-RN",
                "Gaussian noise on the same l2 ball, no PGD loop",
            ),
            (
                "acorn-offset10",
                _ACORN_ADV,
                "offset10_ctc",
                "ACORN (10-bin encoder)",
                "10-bin receptive field instead of 36",
            ),
        ):
            out.append(
                Experiment(
                    id=f"{key}-{suffix}",
                    family="language",
                    title=f"{name} {label}",
                    paper_items=(
                        RN_ITEMS
                        if suffix == "acorn-rn"
                        else OFFSET10_ITEMS
                        if suffix == "acorn-offset10"
                        else LANGUAGE_WITH_EXAMPLES
                        if key in ("nlp21", "speech45")
                        else LANGUAGE_ITEMS
                    ),
                    datasets=(key,),
                    build=_language([key], adv, 150, recipe),
                    summary=f"{label} on {name}: {what}.",
                )
            )
    out.append(
        Experiment(
            id="language-acorn-multi",
            family="language",
            title="ACORN-Multi on all four language datasets",
            paper_items=LANGUAGE_ITEMS,
            datasets=tuple(SEQUENCE_KEYS),
            build=_language(list(SEQUENCE_KEYS), _ACORN_ADV, 50),
            summary="ACORN-Multi: one encoder, on NLP10, NLP21, Speech24 and Speech45.",
        )
    )
    return tuple(out)


EXPERIMENTS = _experiments()
