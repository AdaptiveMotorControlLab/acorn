"""The public API: exported names exist, registries agree with ``list_*``, ``ACORN_DATA_DIR`` works."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

import acorn
from acorn import list_recipes
from acorn.utils import constants as constants_mod

PUBLIC_NAMES = [
    "AdvConfig",
    "TrainConfig",
    "SequenceTrainConfig",
    "TrainResult",
    "train_model",
    "load_pretrained",
    "save_run",
    "load_run",
    "list_datasets",
    "list_recipes",
    "set_seed",
    "get_logger",
    "set_verbosity",
    "DATASET_REGISTRY",
    "RECIPE_REGISTRY",
    "SEQUENCE_DATASET_REGISTRY",
    "get_sequence_dataset",
    "SequenceDatasetSpec",
    "register_sequence_recipe",
    "DEFAULT_SEQUENCE_RECIPE",
]


def test_public_names_are_exported():
    missing = [name for name in PUBLIC_NAMES if name not in acorn.__all__]
    assert not missing, f"not in acorn.__all__: {missing}"


def test_every_name_in_all_resolves():
    broken = [name for name in acorn.__all__ if getattr(acorn, name, None) is None]
    assert not broken, f"names in acorn.__all__ that do not exist: {broken}"


def test_internal_helpers_are_not_exported():
    for name in ("train", "resolve_device", "list_pretrained"):
        assert name not in acorn.__all__


def test_version_is_a_non_empty_string():
    assert isinstance(acorn.__version__, str) and acorn.__version__


def test_train_model_is_the_single_dispatcher():
    from acorn.runners import train_model
    from acorn.runners.dispatch import train_model as dispatcher

    assert acorn.train_model is train_model is dispatcher


def test_list_recipes_covers_both_families_and_hides_retired_names():
    recipes = list_recipes()
    assert recipes == sorted(recipes)
    assert {"offset36_gru", "offset36_cebra", "offset36_ctc"} <= set(recipes)
    assert not {"offset36_gru_advdec", "offset36_gru_advenc"} & set(recipes)
    assert "offset36_ctc" in list_recipes(label_format="sequence")
    assert "offset36_ctc" not in list_recipes(label_format="time_bin_aligned")
    assert acorn.DEFAULT_SEQUENCE_RECIPE in recipes


def test_submodules_reexport_the_training_api():
    import acorn.train as train

    for name in ("TrainConfig", "TrainResult", "AdvConfig", "SequenceTrainConfig", "set_seed"):
        assert name in train.__all__
        assert getattr(train, name) is getattr(acorn, name)


@pytest.fixture
def reload_constants():
    """Reload ``acorn.utils.constants`` under the current environment, then restore it."""
    yield lambda: importlib.reload(constants_mod)
    importlib.reload(constants_mod)


def test_data_dir_follows_the_environment_variable(monkeypatch, tmp_path, reload_constants):
    monkeypatch.setenv("ACORN_DATA_DIR", str(tmp_path / "custom"))
    reload_constants()
    assert constants_mod.DATA_DIR == tmp_path / "custom"


def test_data_dir_defaults_to_data_in_the_working_directory_without_creating_it(
    monkeypatch, tmp_path, reload_constants
):
    monkeypatch.delenv("ACORN_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    reload_constants()
    assert constants_mod.DATA_DIR == Path("./data")
    assert not (tmp_path / "data").exists()  # importing the package creates nothing
