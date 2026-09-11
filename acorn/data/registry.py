"""Dataset registry: single source of truth for dataset metadata.

Adding a new dataset that already matches an existing on-disk format (XDS-raw or
Pop pickle) is usually one new :class:`DatasetSpec` entry below. A genuinely new
file format still needs a branch in :mod:`acorn.data.loader`.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from acorn.models.label_format import LabelFormat

JANGO_LABEL_NAMES = [
    "EMG_ECRb",
    "EMG_ECRl",
    "EMG_ECU",
    "EMG_EDCr",
    "EMG_FCR",
    "EMG_FCU",
    "EMG_FDP",
]
POP_LABEL_NAMES = [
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
    """All per-dataset knobs used by loading, training, and plot export."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    xds_name: str
    num_days: int
    use_smooth: bool
    xds_smooth: bool
    gdrive_url: str
    plot_type: str
    panel: str
    title: str
    label_names: tuple[str, ...]
    expected_n_neurons: int | None = 96
    file_type: str = "7z"
    label_format: LabelFormat = "time_bin_aligned"
    original_name: str | None = None
    plot_channels: tuple[str, ...] | None = None
    plot_channel_display: tuple[str, ...] | None = None
    pos_dims: tuple[int, ...] | None = None
    dayk_override: int | None = None
    # If False, available for download/load but omitted from list_datasets().
    train_enabled: bool = True

    def resolved_original_name(self) -> str:
        if self.original_name is not None:
            return self.original_name
        if self.xds_name.endswith("_raw"):
            return self.xds_name[:-4]
        return self.xds_name


# ---------------------------------------------------------------------------
# Canonical registry (short key → DatasetSpec)
# ---------------------------------------------------------------------------

DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "jango": DatasetSpec(
        key="jango",
        xds_name="Jango_ISO_2015_raw",
        num_days=20,
        use_smooth=True,
        xds_smooth=False,
        gdrive_url="https://drive.google.com/file/d/1TCd3bFniniZdSg5w1bOgsgZ7-0PDA2-a/view?usp=sharing",
        plot_type="emg",
        panel="A",
        title="Isometric wrist",
        label_names=tuple(JANGO_LABEL_NAMES),
        plot_channels=("EMG_EDCr", "EMG_FCR"),
        plot_channel_display=("EDCr", "FCR"),
        dayk_override=19,
    ),
    "mihili_co": DatasetSpec(
        key="mihili_co",
        xds_name="Mihili_CO_2014_raw",
        num_days=11,
        use_smooth=True,
        xds_smooth=False,
        gdrive_url="https://drive.google.com/file/d/10ITSrl_-iuwaPi0KxZBxPnDeCHX0agPz/view?usp=sharing",
        plot_type="co_reach",
        panel="C",
        title="CO reach",
        label_names=tuple(CURSOR_LABEL_NAMES),
        pos_dims=(0, 1),
        dayk_override=10,
    ),
    "mihili_rt": DatasetSpec(
        key="mihili_rt",
        xds_name="Mihili_RT_2013_2014_raw",
        num_days=11,
        use_smooth=True,
        xds_smooth=False,
        gdrive_url="https://drive.google.com/file/d/1U-IhuqPnL0Bm9rzRwhCgpe4MdRNM1og3/view?usp=sharing",
        plot_type="rt_reach",
        panel="D",
        title="RT reach",
        label_names=tuple(CURSOR_LABEL_NAMES),
        pos_dims=(0, 1),
        dayk_override=10,
    ),
    "pop": DatasetSpec(
        key="pop",
        xds_name="Pop_PG_2021",
        num_days=9,
        use_smooth=False,
        xds_smooth=True,
        gdrive_url="https://drive.google.com/file/d/11MWhHSNnDyclHofq6w8sN_fpYSmzKhFV/view?usp=sharing",
        original_name="Pop_PG_2021",
        plot_type="emg",
        panel="B",
        title="Power grasp",
        label_names=tuple(POP_LABEL_NAMES),
        plot_channels=("4DI", "EPM"),
        plot_channel_display=("4DI", "EPM"),
        dayk_override=8,
    ),
    # Downloadable but not in the default training suite (kept for DatasetLoader parity).
    "chewie_co": DatasetSpec(
        key="chewie_co",
        xds_name="Chewie_CO_2016_raw",
        num_days=12,
        use_smooth=True,
        xds_smooth=False,
        gdrive_url="https://drive.google.com/file/d/1J2ukcUyev4n1JkljD61BKZoPXuOa05pP/view?usp=sharing",
        plot_type="co_reach",
        panel="C",
        title="CO reach (Chewie)",
        label_names=tuple(CURSOR_LABEL_NAMES),
        pos_dims=(0, 1),
        train_enabled=False,
    ),
}

# Short key → XDS long name, for runners (train_enabled only).
DATASETS: dict[str, str] = {
    key: spec.xds_name for key, spec in DATASET_REGISTRY.items() if spec.train_enabled
}

# Expected value for currently-enabled datasets (advisory; runners infer from data).
# Prefer ``spec.expected_n_neurons`` / ``bundle["n_neurons"]`` for new code.
N_NEURONS = 96

# XDS long-name views used by DatasetLoader (includes download-only entries).
_XDS_BY_NAME: dict[str, DatasetSpec] = {spec.xds_name: spec for spec in DATASET_REGISTRY.values()}


def get_dataset(key: str) -> DatasetSpec:
    if key in DATASET_REGISTRY:
        return DATASET_REGISTRY[key]
    from acorn.data.sequence.registry import SEQUENCE_DATASET_REGISTRY

    if key in SEQUENCE_DATASET_REGISTRY:
        raise KeyError(
            f"Dataset key {key!r} is registered for sequence training. "
            "Use get_sequence_dataset, not get_dataset."
        )
    raise KeyError(f"Unknown dataset key {key!r}. Choices: {list(DATASET_REGISTRY)}")


def get_dataset_by_xds_name(xds_name: str) -> DatasetSpec:
    if xds_name not in _XDS_BY_NAME:
        raise KeyError(f"Unknown XDS dataset name {xds_name!r}.")
    return _XDS_BY_NAME[xds_name]


def list_datasets(
    *, train_enabled_only: bool = True, label_format: LabelFormat | None = None
) -> list[str]:
    """Sorted union of registered dataset keys (training-enabled by default)."""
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
    return list(_XDS_BY_NAME.keys())


def loader_dataset_urls() -> dict[str, str]:
    return {name: spec.gdrive_url for name, spec in _XDS_BY_NAME.items()}


def loader_file_types() -> dict[str, str]:
    return {name: spec.file_type for name, spec in _XDS_BY_NAME.items()}


def loader_num_days() -> dict[str, int]:
    return {name: spec.num_days for name, spec in _XDS_BY_NAME.items()}


def loader_original_names() -> dict[str, str]:
    return {name: spec.resolved_original_name() for name, spec in _XDS_BY_NAME.items()}
