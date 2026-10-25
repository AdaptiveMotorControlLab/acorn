"""Dataset registry: single source of truth for dataset metadata.

Time-bin specs live under :mod:`acorn.data.groups` and are merged here. Macaque
XDS archives, Perich NWB recordings, and hippocampus joblib dumps each have a
group. Specs do not choose a training recipe. A genuinely new file format still
needs a loader in that group.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

from acorn.data.aliases import normalize_dataset_key, unknown_key_hint
from acorn.models.label_format import LabelFormat

IWJ_LABEL_NAMES = [
    "EMG_ECRb",
    "EMG_ECRl",
    "EMG_ECU",
    "EMG_EDCr",
    "EMG_FCR",
    "EMG_FCU",
    "EMG_FDP",
]
PGP_LABEL_NAMES = [
    "APB",
    "FPB",
    "Lum",
    "PT",
    "FDS1",
    "FCR2",
    "FCU1",
    "FDP",
    "1DI",
    "4DI",
    "EPM",
]
CURSOR_LABEL_NAMES = [
    "curs_px",
    "curs_py",
    "curs_vx",
    "curs_vy",
    "curs_ax",
    "curs_ay",
]


class DatasetSpec(BaseModel):
    """Time-bin dataset record used by loading, training, and plot export.

    ``dataset_group`` is ``perich``, ``hippo``, or ``macaque``. Field values
    are the source of truth for paths, smoothing, and plot metadata.
    ``paper_name`` is the display name used in logs, plots, and docs
    (``"IW-J"``, ``"CO-C 1"``); it defaults to ``key``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _default_paper_name(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("paper_name") and "key" in data:
            data = {**data, "paper_name": data["key"]}
        return data

    key: str
    xds_name: str
    num_days: int
    use_smooth: bool
    xds_smooth: bool
    plot_type: str
    panel: str
    title: str
    label_names: tuple[str, ...]
    paper_name: str = ""
    dataset_group: str = "macaque"
    http_url: str | None = None
    dryad_doi: str | None = None
    dryad_filename: str | None = None
    approx_download_size_gb: float | None = None
    expected_n_neurons: int | None = 96
    file_type: str = "7z"
    label_format: LabelFormat = "time_bin_aligned"
    original_name: str | None = None
    plot_channels: tuple[str, ...] | None = None
    plot_channel_display: tuple[str, ...] | None = None
    pos_dims: tuple[int, ...] | None = None
    # Unseen day used for the trace plots (0-based index into the dataset's days).
    showcase_unseen_day: int | None = None
    # If False, available for download/load but omitted from list_datasets().
    train_enabled: bool = True

    def resolved_original_name(self) -> str:
        if self.original_name is not None:
            return self.original_name
        if self.xds_name.endswith("_raw"):
            return self.xds_name[:-4]
        return self.xds_name


def _build_registry() -> dict[str, DatasetSpec]:
    from acorn.data.groups.hippo import HIPPO_SPECS
    from acorn.data.groups.macaque import MACAQUE_SPECS
    from acorn.data.groups.perich import PERICH_SPECS

    merged: dict[str, DatasetSpec] = {}
    for part in (MACAQUE_SPECS, PERICH_SPECS, HIPPO_SPECS):
        overlap = set(merged) & set(part)
        if overlap:
            raise ValueError(f"Duplicate dataset keys: {sorted(overlap)}")
        merged.update(part)
    return merged


# ---------------------------------------------------------------------------
# Canonical registry (short key → DatasetSpec)
# ---------------------------------------------------------------------------

DATASET_REGISTRY: dict[str, DatasetSpec] = _build_registry()

# Short key → XDS long name, for runners (train_enabled only).
DATASETS: dict[str, str] = {
    key: spec.xds_name for key, spec in DATASET_REGISTRY.items() if spec.train_enabled
}

# Expected value for currently-enabled datasets (advisory; runners infer from data).
# Prefer ``spec.expected_n_neurons`` / ``bundle["n_neurons"]`` for new code.
N_NEURONS = 96

# Lookup by on-disk / xds_name (includes Perich and hippocampus keys).
_XDS_BY_NAME: dict[str, DatasetSpec] = {spec.xds_name: spec for spec in DATASET_REGISTRY.values()}

# XDS/Dryad map used by DatasetLoader (only specs that have a Dryad archive).
_DOWNLOADABLE_BY_XDS: dict[str, DatasetSpec] = {
    spec.xds_name: spec for spec in DATASET_REGISTRY.values() if spec.dryad_doi
}


def get_dataset(key: str) -> DatasetSpec:
    """Return the time-bin :class:`DatasetSpec` for ``key``.

    Parameters
    ----------
    key : str
        Canonical key such as ``iw_j`` or ``perich_rt_m_3``, a paper name
        (``"IW-J"``, ``"CO-C 1"``), or a legacy key (``jango``). Matching is
        case-insensitive.

    Returns
    -------
    DatasetSpec
        Frozen spec for that key.

    Raises
    ------
    KeyError
        If ``key`` is unknown, or is registered only for sequence training.
    """
    canonical = normalize_dataset_key(key)
    if canonical in DATASET_REGISTRY:
        return DATASET_REGISTRY[canonical]
    from acorn.data.sequence.registry import SEQUENCE_DATASET_REGISTRY

    if canonical in SEQUENCE_DATASET_REGISTRY:
        raise KeyError(
            f"Dataset key {key!r} is registered for sequence training. "
            "Use get_sequence_dataset, not get_dataset."
        )
    raise KeyError(
        f"Unknown dataset key {key!r}. Canonical keys: {list(DATASET_REGISTRY)}. "
        f"{unknown_key_hint()}"
    )


def dataset_paper_name(key: str) -> str:
    """Display name for ``key`` (``"IW-J"``, ``"NLP21"``, ``"CO-C 1"``); ``key`` if unregistered."""
    from acorn.data.sequence.registry import SEQUENCE_DATASET_REGISTRY

    canonical = normalize_dataset_key(key)
    if canonical in DATASET_REGISTRY:
        return DATASET_REGISTRY[canonical].paper_name
    if canonical in SEQUENCE_DATASET_REGISTRY:
        return SEQUENCE_DATASET_REGISTRY[canonical].paper_name
    return key


def get_dataset_by_xds_name(xds_name: str) -> DatasetSpec:
    if xds_name not in _XDS_BY_NAME:
        raise KeyError(f"Unknown XDS dataset name {xds_name!r}.")
    return _XDS_BY_NAME[xds_name]


def list_datasets(
    *, train_enabled_only: bool = True, label_format: LabelFormat | None = None
) -> list[str]:
    """Sorted union of registered dataset keys.

    Parameters
    ----------
    train_enabled_only : bool, optional
        If True (default), omit time-bin keys with ``train_enabled=False``
        and omit the in-memory sequence ``demo`` session.
    label_format : {None, 'time_bin_aligned', 'sequence'}, optional
        Restrict to one family. ``None`` returns the union.

    Returns
    -------
    list of str
        Sorted registry keys.

    Raises
    ------
    ValueError
        If ``label_format`` is not a known family.
    """
    from acorn.data.sequence.registry import SEQUENCE_DATASET_REGISTRY

    tba = list(DATASETS) if train_enabled_only else list(DATASET_REGISTRY)
    seq = [key for key, spec in SEQUENCE_DATASET_REGISTRY.items() if not spec.demo_only]
    if label_format is None:
        return sorted(set(tba) | set(seq))
    if label_format == "time_bin_aligned":
        return sorted(tba)
    if label_format == "sequence":
        return sorted(seq)
    raise ValueError(
        f"Invalid label_format {label_format!r}. Use 'time_bin_aligned' or 'sequence'."
    )


def dataset_loading_flags(dataset_name: str) -> tuple[bool, bool]:
    """Return ``(use_smooth, xds_smooth)`` for a full dataset name."""
    return (
        _XDS_BY_NAME[dataset_name].use_smooth,
        _XDS_BY_NAME[dataset_name].xds_smooth,
    )


def loader_dataset_names() -> list[str]:
    return list(_DOWNLOADABLE_BY_XDS.keys())


def loader_dataset_urls() -> dict[str, str]:
    """Dryad archive filename for each downloadable macaque dataset."""
    return {
        name: spec.dryad_filename
        for name, spec in _DOWNLOADABLE_BY_XDS.items()
        if spec.dryad_filename
    }


def loader_file_types() -> dict[str, str]:
    return {name: spec.file_type for name, spec in _DOWNLOADABLE_BY_XDS.items()}


def loader_num_days() -> dict[str, int]:
    return {name: spec.num_days for name, spec in _DOWNLOADABLE_BY_XDS.items()}


def loader_original_names() -> dict[str, str]:
    return {name: spec.resolved_original_name() for name, spec in _DOWNLOADABLE_BY_XDS.items()}
