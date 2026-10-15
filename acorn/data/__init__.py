"""Data registry, loading, and train/test splits."""

from acorn.data.aliases import normalize_dataset_key
from acorn.data.loader import DatasetLoader
from acorn.data.registry import (
    DATASET_REGISTRY,
    DATASETS,
    N_NEURONS,
    DatasetSpec,
    dataset_loading_flags,
    get_dataset,
    list_datasets,
)
from acorn.data.sequence.collate import SequenceSession
from acorn.data.sequence.loaders import load_sequence_session
from acorn.data.sequence.registry import (
    SEQUENCE_DATASET_REGISTRY,
    SequenceDatasetSpec,
    get_sequence_dataset,
)
from acorn.data.splits import TRAIN_FRAC, load_day_split, load_day_trials

__all__ = [
    "DATASET_REGISTRY",
    "DATASETS",
    "SEQUENCE_DATASET_REGISTRY",
    "DatasetLoader",
    "DatasetSpec",
    "N_NEURONS",
    "SequenceDatasetSpec",
    "SequenceSession",
    "TRAIN_FRAC",
    "dataset_loading_flags",
    "get_dataset",
    "get_sequence_dataset",
    "list_datasets",
    "load_day_split",
    "load_day_trials",
    "load_sequence_session",
    "normalize_dataset_key",
]
