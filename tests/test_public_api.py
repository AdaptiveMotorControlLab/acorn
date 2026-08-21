"""Public package API + DATA_DIR override smoke tests."""

import importlib

import acorn
from acorn import list_datasets, list_recipes
from acorn.utils import constants as constants_mod


def test_public_exports():
    assert hasattr(acorn, "TrainConfig")
    assert hasattr(acorn, "AdvConfig")
    assert hasattr(acorn, "train_model")
    assert hasattr(acorn, "DATASET_REGISTRY")
    assert hasattr(acorn, "RECIPE_REGISTRY")
    assert "train" not in acorn.__all__
    assert set(list_datasets()) == {"jango", "mihili_co", "mihili_rt", "pop"}
    assert "offset36_gru" in list_recipes()
    assert "offset36_gru_advdec" in list_recipes()
    assert isinstance(acorn.__version__, str)
    assert acorn.__version__


def test_data_dir_env_override(monkeypatch):
    monkeypatch.setenv("ACORN_DATA_DIR", "/tmp/custom_monkey_data")
    importlib.reload(constants_mod)
    assert str(constants_mod.DATA_DIR) == "/tmp/custom_monkey_data"
    # restore default for other tests
    monkeypatch.delenv("ACORN_DATA_DIR", raising=False)
    importlib.reload(constants_mod)
    assert str(constants_mod.DATA_DIR) == "/data/hossein/data"
