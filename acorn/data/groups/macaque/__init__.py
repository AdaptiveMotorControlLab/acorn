"""Macaque motor dataset specs: IW-J, CO-M, RT-M, PG-P (and an untrained CO set)."""

from __future__ import annotations

from pathlib import Path

from acorn.data.registry import (
    CURSOR_LABEL_NAMES,
    IWJ_LABEL_NAMES,
    PGP_LABEL_NAMES,
    DatasetSpec,
)

MACAQUE_DRYAD_DOI = "10.5061/dryad.cvdncjt7n"


def session_filenames(dest_dir: Path) -> list[str]:
    """Session files at the dataset folder root (archives, helpers and README omitted)."""
    dest_dir = Path(dest_dir)
    if not dest_dir.is_dir():
        return []
    skip_suffixes = {".py", ".7z", ".zip", ".tgz", ".tar"}
    names: list[str] = []
    for path in dest_dir.iterdir():
        if not path.is_file() or path.name == "README.md":
            continue
        suffixes = [suffix.lower() for suffix in path.suffixes]
        if path.suffix.lower() in skip_suffixes or suffixes[-2:] == [".tar", ".gz"]:
            continue
        names.append(path.name)
    return sorted(names)


def is_ready(dest_dir: Path, num_days: int) -> bool:
    return len(session_filenames(dest_dir)) >= num_days


MACAQUE_SPECS: dict[str, DatasetSpec] = {
    "iw_j": DatasetSpec(
        key="iw_j",
        paper_name="IW-J",
        dataset_group="macaque",
        xds_name="Jango_ISO_2015_raw",
        num_days=20,
        use_smooth=True,
        xds_smooth=False,
        dryad_doi=MACAQUE_DRYAD_DOI,
        dryad_filename="Jango_ISO_2015.7z",
        approx_download_size_gb=4.01,
        plot_type="emg",
        panel="A",
        title="Isometric wrist",
        label_names=tuple(IWJ_LABEL_NAMES),
        plot_channels=("EMG_FCR",),
        plot_channel_display=("FCR",),
        showcase_unseen_day=19,
    ),
    "co_m": DatasetSpec(
        key="co_m",
        paper_name="CO-M",
        dataset_group="macaque",
        xds_name="Mihili_CO_2014_raw",
        num_days=11,
        use_smooth=True,
        xds_smooth=False,
        dryad_doi=MACAQUE_DRYAD_DOI,
        dryad_filename="Mihili_CO_2014.7z",
        approx_download_size_gb=0.68,
        plot_type="co_reach",
        panel="C",
        title="CO reach",
        label_names=tuple(CURSOR_LABEL_NAMES),
        pos_dims=(0, 1),
        showcase_unseen_day=10,
    ),
    "rt_m": DatasetSpec(
        key="rt_m",
        paper_name="RT-M",
        dataset_group="macaque",
        xds_name="Mihili_RT_2013_2014_raw",
        num_days=11,
        use_smooth=True,
        xds_smooth=False,
        dryad_doi=MACAQUE_DRYAD_DOI,
        dryad_filename="Mihili_RT_2013_2014.7z",
        approx_download_size_gb=1.23,
        plot_type="rt_reach",
        panel="D",
        title="RT reach",
        label_names=tuple(CURSOR_LABEL_NAMES),
        pos_dims=(0, 1),
        showcase_unseen_day=10,
    ),
    "pg_p": DatasetSpec(
        key="pg_p",
        paper_name="PG-P",
        dataset_group="macaque",
        xds_name="Pop_PG_2021",
        num_days=9,
        use_smooth=False,
        xds_smooth=True,
        dryad_doi=MACAQUE_DRYAD_DOI,
        dryad_filename="Pop_PG_2021.7z",
        approx_download_size_gb=0.04,
        original_name="Pop_PG_2021",
        plot_type="emg",
        panel="B",
        title="Power grasp",
        label_names=tuple(PGP_LABEL_NAMES),
        plot_channels=("EPM",),
        plot_channel_display=("EPM",),
        showcase_unseen_day=8,
    ),
    # Downloadable but not in the default training suite (kept for DatasetLoader parity).
    "chewie_co": DatasetSpec(
        key="chewie_co",
        dataset_group="macaque",
        xds_name="Chewie_CO_2016_raw",
        num_days=12,
        use_smooth=True,
        xds_smooth=False,
        dryad_doi=MACAQUE_DRYAD_DOI,
        dryad_filename="Chewie_CO_2016.7z",
        approx_download_size_gb=0.59,
        plot_type="co_reach",
        panel="C",
        title="CO reach (Chewie)",
        label_names=tuple(CURSOR_LABEL_NAMES),
        pos_dims=(0, 1),
        train_enabled=False,
    ),
}
