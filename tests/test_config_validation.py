"""Configs reject bad values with a message that says what is wrong."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from acorn import AdvConfig, SequenceTrainConfig, TrainConfig

MOTOR = {"dataset_keys": ["iw_j"]}
LANGUAGE = {"dataset_keys": ["nlp21"]}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_batch", 0),
        ("embedding_dim", -64),
        ("temperature", 0.0),
        ("enc_lr", -1e-3),
    ],
)
def test_motor_config_rejects_non_positive_sizes_and_rates(field, value):
    with pytest.raises(ValidationError, match=field):
        TrainConfig(**MOTOR, **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kernel", 0),
        ("dropout", 1.0),
        ("dropout", -0.1),
        ("validation_every", 0),
        ("enc_lr", 0.0),
    ],
)
def test_language_config_rejects_non_positive_sizes_and_rates(field, value):
    with pytest.raises(ValidationError, match=field):
        SequenceTrainConfig(**LANGUAGE, **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [("steps", -1), ("eps", -0.5), ("alpha", 0.0)],
)
def test_adversarial_budget_must_be_non_negative(field, value):
    with pytest.raises(ValidationError, match=field):
        AdvConfig(**{field: value})


def test_zero_epsilon_and_zero_steps_are_allowed():
    assert AdvConfig(eps=0.0, steps=0).eps == 0.0


def test_unknown_adversarial_style_lists_the_valid_ones():
    with pytest.raises(ValidationError) as err:
        AdvConfig(style="sphere")
    message = str(err.value)
    for style in ("channel", "time_bin", "global", "oneshot"):
        assert style in message


@pytest.mark.parametrize(
    "bad",
    [
        {"decoder_adv": "gradient"},
        {"enc_optimizer": "SGD"},
        {"conditional": "behavior"},
        {"device": "tpu"},
    ],
)
def test_motor_config_rejects_unknown_choices(bad):
    with pytest.raises(ValidationError):
        TrainConfig(**MOTOR, **bad)


def test_unknown_dataset_key_names_the_key_and_the_valid_choices():
    with pytest.raises(ValidationError) as err:
        TrainConfig(dataset_keys=["iwj"])
    message = str(err.value)
    assert "iwj" in message
    assert "iw_j" in message
    with pytest.raises(ValidationError) as err:
        SequenceTrainConfig(dataset_keys=["nlp_21"])
    assert "nlp_21" in str(err.value)
    assert "nlp21" in str(err.value)


def test_dataset_keys_are_required_and_cannot_be_empty():
    with pytest.raises(ValidationError, match="dataset_keys"):
        TrainConfig()  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="No dataset keys"):
        TrainConfig(dataset_keys=[])


def test_a_misspelled_field_is_an_error_not_silently_ignored():
    with pytest.raises(ValidationError, match="n_batches"):
        TrainConfig(**MOTOR, n_batches=10)
    with pytest.raises(ValidationError, match="kernal"):
        SequenceTrainConfig(**LANGUAGE, kernal=8)


def test_configs_are_frozen():
    cfg = TrainConfig(**MOTOR)
    with pytest.raises(ValidationError):
        cfg.n_batch = 5  # type: ignore[misc]


@pytest.mark.parametrize(
    "cfg",
    [
        TrainConfig(**MOTOR, n_batch=123, adv=AdvConfig(style="time_bin", eps=0.3)),
        SequenceTrainConfig(**LANGUAGE, kernel=8, adv=AdvConfig(enabled=False)),
    ],
    ids=["motor", "language"],
)
def test_a_config_survives_a_dict_round_trip(cfg):
    assert type(cfg)(**cfg.model_dump()) == cfg
