"""Regression guards for TrainConfig / CLI defaults (mgd8 recipe)."""

import pytest
from pydantic import BaseModel, ValidationError

from acorn.data.loader import DATA_DIR as LOADER_DATA_DIR
from acorn.data.registry import DatasetSpec
from acorn.models.registry import RecipeSpec
from acorn.train.config import (
    DEFAULT_DATASETS,
    N_BATCHES,
    N_DECODER_BATCHES,
    AdvConfig,
    TrainConfig,
    build_parser,
    config_from_cli,
)
from acorn.utils.constants import DATA_DIR


def test_data_dir_canonical():
    assert str(DATA_DIR) == "/data/hossein/data"
    assert LOADER_DATA_DIR == "/data/hossein/data"


def test_train_config_defaults():
    cfg = TrainConfig(dataset_keys=["jango"], output_dir="/tmp/out")
    assert cfg.enc_lr == 3e-5
    assert cfg.batch_size == 256
    assert cfg.n_batch == 30000
    assert cfg.n_decoder_batches == 30000
    assert cfg.temperature == 0.4
    assert cfg.time_offset == 4
    assert cfg.window == 256
    assert cfg.offset == 4
    assert cfg.ceb_out == 64
    assert cfg.encoder_val_checkpoint is True
    assert cfg.decoder_val_checkpoint is True
    assert cfg.recipe == "offset36_gru"
    assert cfg.adv.enabled is True
    assert cfg.adv.style == "bin"
    assert cfg.adv.eps == 0.8
    assert cfg.adv.eps_mode == "fixed"
    assert cfg.adv.norm == "l2"
    assert cfg.adv.steps == 10
    assert cfg.adv.alpha is None


def test_module_level_batch_constants():
    assert N_BATCHES == 30000
    assert N_DECODER_BATCHES == 30000
    assert "jango" in DEFAULT_DATASETS
    assert "mihili_co" in DEFAULT_DATASETS
    assert "mihili_rt" in DEFAULT_DATASETS
    assert "pop" in DEFAULT_DATASETS


def test_legacy_dict_keys():
    cfg = TrainConfig(dataset_keys=["jango", "pop"], output_dir="/tmp/x")
    d = cfg.to_legacy_dict()
    assert d["batchSize"] == 256
    assert d["nBatch"] == 30000
    assert d["adv"] is True
    assert d["adv_style"] == "bin"
    assert d["enc_lr"] == 3e-5
    assert d["dataset_keys"] == ["jango", "pop"]
    assert d["recipe"] == "offset36_gru"


def test_cli_defaults_match_config():
    parser = build_parser()
    # required output-dir must be supplied
    ns = parser.parse_args(["--output-dir", "tmp_cli"])
    assert ns.enc_lr == 3e-5
    assert ns.batchSize == 256
    assert ns.nBatch == 30000
    assert ns.n_decoder_batches == 30000
    assert ns.adv is True
    assert ns.adv_style == "bin"
    assert ns.adv_eps == AdvConfig().eps
    assert ns.temperature == 0.4
    assert ns.window == 256
    assert ns.time_offset == 4
    assert ns.recipe == "offset36_gru"
    cfg = config_from_cli(ns)
    assert isinstance(cfg.adv, AdvConfig)
    assert cfg.adv.enabled is True
    assert cfg.recipe == "offset36_gru"


def test_cli_recipe_flag():
    parser = build_parser()
    ns = parser.parse_args(["--output-dir", "tmp", "--recipe", "offset36_gru"])
    cfg = config_from_cli(ns)
    assert cfg.recipe == "offset36_gru"


def test_cli_mgd14_recipe_flag():
    parser = build_parser()
    ns = parser.parse_args(["--output-dir", "tmp", "--recipe", "offset36_gru_advdec"])
    cfg = config_from_cli(ns)
    assert cfg.recipe == "offset36_gru_advdec"


def test_cli_no_adv():
    parser = build_parser()
    ns = parser.parse_args(["--output-dir", "tmp", "--no-adv"])
    cfg = config_from_cli(ns)
    assert cfg.adv.enabled is False


def test_cli_parity_flag_names():
    """Snapshot of flag destinations expected by runai_ctl / historical CLI."""
    parser = build_parser()
    dests = {a.dest for a in parser._actions}
    expected = {
        "datasets",
        "recipe",
        "offset",
        "batchSize",
        "nBatch",
        "n_decoder_batches",
        "ceb_out",
        "temperature",
        "enc_lr",
        "adv",
        "no_adv",
        "adv_eps",
        "adv_eps_mode",
        "adv_norm",
        "adv_style",
        "adv_alpha",
        "window",
        "seed",
        "output_dir",
        "time_offset",
        "no_encoder_val_checkpoint",
        "no_decoder_val_checkpoint",
        "help",
    }
    assert expected.issubset(dests)
    # Dead flags must stay gone.
    assert "trial_wise" not in dests
    assert "epoch_based" not in dests
    assert "model" not in dests


def test_public_specs_are_pydantic_models():
    assert issubclass(AdvConfig, BaseModel)
    assert issubclass(TrainConfig, BaseModel)
    assert issubclass(DatasetSpec, BaseModel)
    assert issubclass(RecipeSpec, BaseModel)
    with pytest.raises(ValidationError):
        TrainConfig(dataset_keys=["jango"])
    with pytest.raises(ValidationError):
        TrainConfig(dataset_keys=["jango"], output_dir="/tmp/x", unknown_field=1)
    cfg = TrainConfig(dataset_keys=["jango"], output_dir="/tmp/x", adv={"enabled": False})
    assert isinstance(cfg.adv, AdvConfig)
    assert cfg.adv.enabled is False
    dumped = cfg.model_dump()
    assert dumped["dataset_keys"] == ["jango"]
    assert dumped["adv"]["enabled"] is False
