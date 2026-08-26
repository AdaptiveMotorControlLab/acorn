"""Completeness contract for DATASET_REGISTRY."""

from acorn.data.loader import DatasetLoader
from acorn.data.registry import (
    DATASET_REGISTRY,
    DATASETS,
    dataset_loading_flags,
    get_dataset,
    loader_dataset_urls,
    loader_file_types,
    loader_num_days,
    loader_original_names,
)
from acorn.eval.plot_config import (
    FIGURE2_DAY_K,
    PLOT_DEFAULTS,
    figure2_dayk_index,
    plot_channel_indices,
)


def test_train_enabled_keys_match_datasets():
    enabled = {k for k, s in DATASET_REGISTRY.items() if s.train_enabled}
    assert enabled == set(DATASETS)
    assert enabled == {"jango", "mihili_co", "mihili_rt", "pop"}


def test_chewie_download_only():
    assert "chewie_co" in DATASET_REGISTRY
    assert DATASET_REGISTRY["chewie_co"].train_enabled is False
    assert "chewie_co" not in DATASETS
    assert "Chewie_CO_2016_raw" in loader_dataset_urls()


def test_registered_archives_are_7z():
    assert all(spec.file_type == "7z" for spec in DATASET_REGISTRY.values())


def test_every_train_dataset_round_trips_plot_and_flags():
    for key, spec in DATASET_REGISTRY.items():
        if not spec.train_enabled:
            continue
        use_smooth, xds_smooth = dataset_loading_flags(spec.xds_name)
        assert use_smooth == spec.use_smooth
        assert xds_smooth == spec.xds_smooth
        assert key in PLOT_DEFAULTS
        dayk = figure2_dayk_index(key, spec.num_days)
        assert isinstance(dayk, int)
        if spec.dayk_override is not None:
            assert dayk == spec.dayk_override
            assert FIGURE2_DAY_K[key] == spec.dayk_override
        n_labels = len(spec.label_names)
        indices, display = plot_channel_indices(key, n_labels)
        assert len(indices) >= 1
        assert len(display) == len(indices)


def test_loader_views_cover_all_registry_xds_names():
    urls = loader_dataset_urls()
    types = loader_file_types()
    days = loader_num_days()
    originals = loader_original_names()
    for spec in DATASET_REGISTRY.values():
        assert spec.xds_name in urls
        assert urls[spec.xds_name] == spec.gdrive_url
        assert types[spec.xds_name] == spec.file_type
        assert days[spec.xds_name] == spec.num_days
        assert originals[spec.xds_name] == spec.resolved_original_name()


def test_dataset_loader_class_attrs_derived():
    assert set(DatasetLoader.dataset_urls) == set(loader_dataset_urls())
    assert DatasetLoader.num_days == loader_num_days()
    assert DatasetLoader.file_types == loader_file_types()


def test_get_dataset_and_n_neurons_default():
    jango = get_dataset("jango")
    assert jango.n_neurons == 96
    assert jango.xds_name == "Jango_ISO_2015_raw"
    for spec in DATASET_REGISTRY.values():
        if spec.train_enabled:
            assert spec.n_neurons == 96
