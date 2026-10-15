"""Recipe registry + Protocol surface checks."""

import pytest

from acorn.models.decoder import GRUDecoder
from acorn.models.interfaces import DecoderModel, EncoderModel
from acorn.models.registry import (
    DEFAULT_RECIPE,
    RECIPE_REGISTRY,
    get_recipe,
    list_recipes,
)
from acorn.train.encoder_trainer import EncoderTrainer


def _has_callable(cls, name: str) -> bool:
    return callable(getattr(cls, name, None))


def test_default_recipe_registered():
    assert DEFAULT_RECIPE == "offset36_gru"
    assert DEFAULT_RECIPE in RECIPE_REGISTRY
    assert DEFAULT_RECIPE in list_recipes()
    spec = get_recipe()
    assert spec.name == DEFAULT_RECIPE
    assert spec.multi_cls is not None
    assert spec.decoder_cls is GRUDecoder
    assert spec.encoder_trainer_cls is EncoderTrainer
    assert spec.decoder_kwargs is None
    assert spec.trainer_cls is EncoderTrainer


def test_offset36_cebra_recipe_registered():
    from acorn.models.cebra_fit_model import CebraFitModel
    from acorn.models.interfaces import EncoderModel
    from acorn.train.cebra_fit import CebraFitTrainer

    spec = get_recipe("offset36_cebra")
    assert spec.encoder_trainer_cls is CebraFitTrainer
    assert spec.trainer_cls is CebraFitTrainer
    multi = spec.build_multi(hidden_dim=8, embedding_dim=4)
    assert isinstance(multi, CebraFitModel)
    assert isinstance(multi, EncoderModel)


def test_every_recipe_builds_and_satisfies_encoder_surface():
    required_encoder = [
        "add_session",
        "encode",
        "encode_windows",
        "transform",
        "get_offset",
        "set_session_decoder",
        "session_decoder",
        "session_encoder",
        "encoder_parameters",
        "freeze_decoder",
        "unfreeze_encoder",
        "encoder_train",
        "decoder_train",
        "to",
        "eval",
    ]
    for name, spec in RECIPE_REGISTRY.items():
        multi = spec.build_multi(hidden_dim=32, embedding_dim=8)
        for method in required_encoder:
            assert _has_callable(multi, method), f"{name} missing {method}"
        assert isinstance(multi, EncoderModel), f"{name} does not satisfy EncoderModel"


def test_every_decoder_cls_satisfies_decoder_surface():
    required_decoder = ["fit", "score", "forward"]
    for name, spec in RECIPE_REGISTRY.items():
        for method in required_decoder:
            assert _has_callable(spec.decoder_cls, method), f"{name} decoder missing {method}"
        extra = dict(spec.decoder_kwargs or {})
        dec = spec.decoder_cls(
            embedding_dim=8, hidden=16, layers=1, n_labels=2, n_train_steps=1, **extra
        )
        assert hasattr(dec, "best_epoch_")
        assert hasattr(dec, "best_val_r2_")
        assert isinstance(dec, DecoderModel), f"{name} decoder does not satisfy DecoderModel"


def test_get_recipe_unknown():
    with pytest.raises(KeyError, match="does_not_exist"):
        get_recipe("does_not_exist")


def test_asking_the_wrong_registry_for_a_recipe_names_the_right_getter():
    from acorn.models.registry import get_sequence_recipe

    with pytest.raises(KeyError, match="get_sequence_recipe"):
        get_recipe("offset36_ctc")
    with pytest.raises(KeyError, match="get_recipe"):
        get_sequence_recipe("offset36_gru")
