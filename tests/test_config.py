"""Training configs: paper defaults, device handling and the dict form used by the runners.

Rejection of bad values lives in ``test_config_validation.py``; old field names in
``test_model_compat.py``; dataset-key normalization in ``test_dataset_keys.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from pydantic import ValidationError

import acorn._vendor.cebra.integrations.sklearn.dataset as sklearn_dataset
from acorn.runners.multi_session import train_model
from acorn.train.cebra_contrastive import build_cebra_train_dataset
from acorn.train.config import AdvConfig, TrainConfig
from acorn.train.sequence.config import SequenceTrainConfig
from acorn.utils.device import cebra_sklearn_device, resolve_device

MOTOR = {"dataset_keys": ["iw_j"]}
LANGUAGE = {"dataset_keys": ["nlp21"]}


def test_motor_defaults_are_the_paper_settings():
    cfg = TrainConfig(**MOTOR)
    assert cfg.embedding_dim == 64  # d = 64 in the paper
    assert cfg.temperature == 0.4
    assert cfg.recipe == "offset36_gru"
    assert cfg.adv.enabled
    assert cfg.adv.steps == 10
    assert cfg.adv.norm == "l2"
    assert cfg.device == "auto"
    assert not cfg.zscore
    assert cfg.output_dir is None  # training returns results in memory; saving is opt-in


def test_language_defaults_are_the_paper_settings():
    cfg = SequenceTrainConfig(**LANGUAGE)
    assert cfg.recipe == "offset36_ctc"
    assert cfg.device == "auto"
    assert cfg.output_dir is None
    assert (cfg.enc_lr, cfg.lr_end, cfg.n_batch, cfg.batch_size) == (0.02, 0.002, 20000, 16)
    assert (cfg.kernel, cfg.stride, cfg.hidden, cfg.layers) == (32, 4, 1024, 5)
    assert (cfg.dropout, cfg.bidir, cfg.offset) == (0.4, True, 4)
    assert (cfg.cont_batch, cfg.temperature, cfg.validation_every) == (1024, 0.4, 50)


def test_the_runner_dict_carries_every_setting_under_its_runner_name():
    cfg = TrainConfig(
        dataset_keys=["iw_j", "pg_p"],
        batch_size=32,
        n_batch=10,
        decoder_adv="oneshot",
        conditional=None,
        adv=AdvConfig(style="time_bin"),
    )
    legacy = cfg.to_legacy_dict()
    assert legacy["batchSize"] == 32
    assert legacy["nBatch"] == 10
    assert legacy["adv"] is True
    assert legacy["adv_style"] == "time_bin"
    assert legacy["dataset_keys"] == ["iw_j", "pg_p"]
    assert legacy["decoder_adv"] == "oneshot"
    assert legacy["conditional"] is None


def test_encoder_optimizer_controls_reach_the_runner_dict():
    cfg = TrainConfig(**MOTOR, enc_optimizer="Adam", enc_lr_decay=0.1, enc_grad_clip=5.0)
    legacy = cfg.to_legacy_dict()
    assert (legacy["enc_optimizer"], legacy["enc_lr_decay"], legacy["enc_grad_clip"]) == (
        "Adam",
        0.1,
        5.0,
    )
    with pytest.raises(ValidationError, match="enc_lr_decay"):
        TrainConfig(**MOTOR, enc_lr_decay=1.1)


def test_nested_adversarial_settings_may_be_given_as_a_dict():
    cfg = TrainConfig(**MOTOR, adv={"enabled": False})
    assert isinstance(cfg.adv, AdvConfig)
    assert cfg.model_dump()["adv"]["enabled"] is False


# ---------------------------------------------------------------------------- devices


@pytest.mark.parametrize(
    "config_cls, keys", [(TrainConfig, MOTOR), (SequenceTrainConfig, LANGUAGE)]
)
def test_device_strings_fold_to_a_device_type(config_cls, keys):
    assert config_cls(**keys, device="CUDA:0").device == "cuda"
    assert config_cls(**keys, device="cpu").device == "cpu"
    with pytest.raises(ValidationError):
        config_cls(**keys, device=torch.device("cpu"))
    with pytest.raises(ValidationError):
        config_cls(**keys, device="cuda:1")  # only the visible device 0 is supported


def test_training_on_a_cpu_only_machine_gets_past_device_selection(monkeypatch):
    """With no CUDA, ``auto`` and ``cpu`` both proceed to loading data (here: stopped there)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class LoaderConstructed(Exception):
        pass

    def stop_at_the_loader(*_args, **_kwargs):
        raise LoaderConstructed

    monkeypatch.setattr("acorn.runners.multi_session.DatasetLoader", stop_at_the_loader)
    for device in ("auto", "cpu"):
        with pytest.raises(LoaderConstructed):
            train_model(TrainConfig(**MOTOR, device=device))


def test_cebra_dataset_receives_the_device_in_the_form_sklearn_expects(monkeypatch):
    received: list[object] = []

    class FakeSklearnDataset:
        def __init__(self, *_args, device=None, **_kwargs):
            received.append(device)
            self.offset = None
            self.trial_ids = None

    monkeypatch.setattr(sklearn_dataset, "SklearnDataset", FakeSklearnDataset)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    x, y, offset = np.zeros((8, 3)), np.zeros((8, 2)), object()

    resolved = resolve_device("cuda")
    assert resolved == torch.device("cuda:0")
    assert cebra_sklearn_device(resolved) == "cuda:0"
    build_cebra_train_dataset(x, y, offset, resolved)
    assert received[-1] == "cuda:0"

    unindexed = torch.device("cuda")
    build_cebra_train_dataset(x, y, offset, unindexed)
    assert received[-1] is unindexed

    cpu = torch.device("cpu")
    build_cebra_train_dataset(x, y, offset, cpu)
    assert received[-1] is cpu
