"""Recipe registry: encoder-container + decoder + encoder-trainer, bundled.

Register a new recipe with :func:`register_recipe`, then select it via
``--recipe <name>`` (or ``TrainConfig.recipe``).

Each builtin recipe is registered independently (its own imports) so a missing
recipe file cannot prevent another recipe from loading. Deferred imports also
let this module be imported from ``train.config`` without a circular import.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from acorn.models.multi_session import MultiSessionModel

DEFAULT_RECIPE = "offset36_gru"


class RecipeSpec(BaseModel):
    """A registered encoder-container + per-session decoder + encoder trainer."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    name: str
    display_name: str
    multi_cls: type[Any]
    decoder_cls: type[Any]
    # Optional constructor kwargs forwarded to multi_cls(...)
    multi_kwargs: dict[str, Any] | None = None
    decoder_kwargs: dict[str, Any] | None = None
    encoder_trainer_cls: type[Any] | None = None

    def build_multi(self, *, ceb_hidden: int = 256, ceb_out: int = 64):
        kwargs = {"ceb_hidden": ceb_hidden, "ceb_out": ceb_out}
        if self.multi_kwargs:
            kwargs.update(self.multi_kwargs)
        return self.multi_cls(**kwargs)

    def trainer_cls(self) -> type[Any]:
        if self.encoder_trainer_cls is None:
            from acorn.train.encoder_trainer import EncoderTrainer

            return EncoderTrainer
        return self.encoder_trainer_cls


RECIPE_REGISTRY: dict[str, RecipeSpec] = {}


def register_recipe(spec: RecipeSpec) -> RecipeSpec:
    if spec.name in RECIPE_REGISTRY:
        raise ValueError(f"Recipe {spec.name!r} is already registered.")
    RECIPE_REGISTRY[spec.name] = spec
    return spec


def get_recipe(name: str = DEFAULT_RECIPE) -> RecipeSpec:
    _register_builtin_recipes()
    if name not in RECIPE_REGISTRY:
        raise KeyError(f"Unknown recipe {name!r}. Registered: {sorted(RECIPE_REGISTRY)}")
    return RECIPE_REGISTRY[name]


def list_recipes() -> list[str]:
    _register_builtin_recipes()
    return sorted(RECIPE_REGISTRY)


def _register_builtin_recipes() -> None:
    _register_offset36_gru()
    _register_offset36_gru_advdec()


def _register_offset36_gru() -> None:
    if DEFAULT_RECIPE in RECIPE_REGISTRY:
        return
    try:
        from acorn.models.decoder import MonkeyDecoder
        from acorn.train.encoder_trainer import EncoderTrainer
    except ModuleNotFoundError as exc:
        print(f"[recipe] skipped {DEFAULT_RECIPE!r}: {exc}")
        return
    register_recipe(
        RecipeSpec(
            name=DEFAULT_RECIPE,
            display_name="Offset36_multi + MonkeyDecoder (GRU)",
            multi_cls=MultiSessionModel,
            decoder_cls=MonkeyDecoder,
            encoder_trainer_cls=EncoderTrainer,
        )
    )


def _register_offset36_gru_advdec() -> None:
    if "offset36_gru_advdec" in RECIPE_REGISTRY:
        return
    try:
        from acorn.models.decoder_adversarial import AdversarialMonkeyDecoder
        from acorn.train.encoder_trainer_mgd14 import Mgd14EncoderTrainer
    except ModuleNotFoundError as exc:
        print(f"[recipe] skipped 'offset36_gru_advdec': {exc}")
        return
    register_recipe(
        RecipeSpec(
            name="offset36_gru_advdec",
            display_name="Offset36_multi + AdversarialMonkeyDecoder (mgd14)",
            multi_cls=MultiSessionModel,
            decoder_cls=AdversarialMonkeyDecoder,
            decoder_kwargs={"adv_eps": 0.1},
            encoder_trainer_cls=Mgd14EncoderTrainer,
        )
    )


_register_builtin_recipes()
