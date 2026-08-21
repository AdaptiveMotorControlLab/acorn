"""acorn: multi-session CEBRA encoder + GRU decoder for monkey reach/EMG."""

from __future__ import annotations

# Vendored ``cebra/`` lives at the repo root; ensure it is importable before any
# model / train imports that depend on it (console scripts do not start with cwd
# on ``sys.path``).
from acorn.utils.vendor_path import ensure_repo_root_on_path

ensure_repo_root_on_path()

try:
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("acorn")
    except PackageNotFoundError:
        __version__ = "0.1.0"
except ImportError:  # pragma: no cover
    __version__ = "0.1.0"

from acorn.data.registry import DATASET_REGISTRY, DATASETS, DatasetSpec, get_dataset
from acorn.models.registry import (
    DEFAULT_RECIPE,
    RECIPE_REGISTRY,
    RecipeSpec,
    get_recipe,
    list_recipes,
    register_recipe,
)
from acorn.runners.multi_session import train_model
from acorn.train.config import AdvConfig, TrainConfig


def list_datasets(*, train_enabled_only: bool = True) -> list[str]:
    """Return registered dataset keys (training-enabled by default)."""
    if train_enabled_only:
        return sorted(DATASETS)
    return sorted(DATASET_REGISTRY)


__all__ = [
    "AdvConfig",
    "DATASET_REGISTRY",
    "DATASETS",
    "DEFAULT_RECIPE",
    "DatasetSpec",
    "RECIPE_REGISTRY",
    "RecipeSpec",
    "TrainConfig",
    "__version__",
    "get_dataset",
    "get_recipe",
    "list_datasets",
    "list_recipes",
    "register_recipe",
    "train_model",
]
