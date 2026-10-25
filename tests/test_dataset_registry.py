"""Completeness contract for DATASET_REGISTRY."""

import pytest
from pydantic import ValidationError

from acorn.data.registry import (
    DATASET_REGISTRY,
    DATASETS,
    DatasetSpec,
    dataset_loading_flags,
    get_dataset,
    loader_dataset_urls,
    loader_file_types,
    loader_num_days,
    loader_original_names,
)
from acorn.eval.plot_config import (
    PLOT_DEFAULTS,
    SHOWCASE_UNSEEN_DAY,
    plot_channel_indices,
    showcase_unseen_day_index,
)

_MACAQUE_TRAIN = {"iw_j", "co_m", "rt_m", "pg_p"}
_HIPPO_KEYS = {"hippo_achilles", "hippo_buddy", "hippo_cicero", "hippo_gatsby"}
_PERICH_COUNTS = {
    "co_c": 53,
    "rt_c": 15,
    "co_j": 3,
    "co_t": 6,
    "rt_t": 6,
    "co_m": 22,
    "rt_m": 6,
}


def _enabled_keys() -> set[str]:
    return {k for k, s in DATASET_REGISTRY.items() if s.train_enabled}


def test_train_enabled_keys_match_datasets():
    enabled = _enabled_keys()
    assert enabled == set(DATASETS)
    assert _MACAQUE_TRAIN <= enabled
    assert "chewie_co" not in enabled
    perich = {k for k in enabled if k.startswith("perich_")}
    assert len(perich) == 111
    assert not any("rt_j" in k for k in DATASET_REGISTRY)
    assert _HIPPO_KEYS <= enabled
    for slug, count in _PERICH_COUNTS.items():
        keys = [k for k in perich if k.startswith(f"perich_{slug}_")]
        assert len(keys) == count
        assert {int(k.rsplit("_", 1)[1]) for k in keys} == set(range(1, count + 1))


def test_chewie_download_only():
    assert "chewie_co" in DATASET_REGISTRY
    assert DATASET_REGISTRY["chewie_co"].train_enabled is False
    assert "chewie_co" not in DATASETS
    assert DATASET_REGISTRY["chewie_co"].xds_name in loader_dataset_urls()  # it can be downloaded
    assert DATASET_REGISTRY["chewie_co"].dryad_doi == "10.5061/dryad.cvdncjt7n"
    assert DATASET_REGISTRY["chewie_co"].dryad_filename == "Chewie_CO_2016.7z"


def test_dataset_spec_forbids_extra():
    payload = DATASET_REGISTRY["iw_j"].model_dump()
    payload["not_a_field"] = 1
    with pytest.raises(ValidationError):
        DatasetSpec(**payload)


def test_every_train_dataset_round_trips_plot_and_flags():
    for key, spec in DATASET_REGISTRY.items():
        if not spec.train_enabled:
            continue
        use_smooth, xds_smooth = dataset_loading_flags(spec.xds_name)
        assert use_smooth == spec.use_smooth
        assert xds_smooth == spec.xds_smooth
        assert key in PLOT_DEFAULTS
        unseen_day = showcase_unseen_day_index(key, spec.num_days)
        assert isinstance(unseen_day, int)
        if spec.showcase_unseen_day is not None:
            assert unseen_day == spec.showcase_unseen_day
            assert SHOWCASE_UNSEEN_DAY[key] == spec.showcase_unseen_day
        n_labels = len(spec.label_names)
        indices, display = plot_channel_indices(key, n_labels)
        assert len(indices) >= 1
        assert len(display) == len(indices)
        if spec.dataset_group in {"perich", "hippo"}:
            assert spec.pos_dims == (0, 1)
            assert spec.num_days == 1
        if spec.dataset_group == "hippo":
            assert spec.plot_type not in {"emg", "co_reach", "rt_reach"}


def test_plot_channels_name_labels_of_the_dataset():
    for key, spec in DATASET_REGISTRY.items():
        if not spec.train_enabled or not spec.plot_channels:
            continue
        indices, display = plot_channel_indices(key, len(spec.label_names))
        assert [spec.label_names[i] for i in indices] == list(spec.plot_channels)
        assert len(display) == len(indices)


def test_loader_views_cover_all_registry_xds_names():
    urls = loader_dataset_urls()
    types = loader_file_types()
    days = loader_num_days()
    originals = loader_original_names()
    for spec in DATASET_REGISTRY.values():
        if spec.dryad_doi is None:
            assert spec.xds_name not in urls
            continue
        assert spec.xds_name in urls
        assert urls[spec.xds_name] == spec.dryad_filename
        assert spec.dryad_doi == "10.5061/dryad.cvdncjt7n"
        assert spec.approx_download_size_gb is not None
        assert types[spec.xds_name] == spec.file_type
        assert days[spec.xds_name] == spec.num_days
        assert originals[spec.xds_name] == spec.resolved_original_name()


def test_get_dataset_and_n_neurons_default():
    assert get_dataset("iw_j").dataset_group == "macaque"
    for spec in DATASET_REGISTRY.values():
        if spec.train_enabled:
            assert spec.label_format == "time_bin_aligned"
            if spec.dataset_group == "macaque":
                assert spec.expected_n_neurons == 96
            else:
                assert spec.expected_n_neurons is None


def test_list_datasets_sorted_union():
    from acorn.data.registry import list_datasets
    from acorn.data.sequence.registry import SEQUENCE_DATASET_REGISTRY

    seq = [key for key, spec in SEQUENCE_DATASET_REGISTRY.items() if not spec.demo_only]
    assert list_datasets() == sorted(set(DATASETS) | set(seq))
    assert list_datasets(train_enabled_only=False) == sorted(set(DATASET_REGISTRY) | set(seq))
    assert list_datasets(label_format="time_bin_aligned") == sorted(DATASETS)
    assert list_datasets(label_format="time_bin_aligned", train_enabled_only=False) == sorted(
        DATASET_REGISTRY
    )
    assert list_datasets(label_format="sequence") == [
        "nlp10",
        "nlp21",
        "speech24",
        "speech45",
    ]
    assert list_datasets(label_format="sequence", train_enabled_only=False) == [
        "nlp10",
        "nlp21",
        "speech24",
        "speech45",
    ]
    with pytest.raises(ValueError, match="Invalid label_format"):
        list_datasets(label_format="not_a_family")  # type: ignore[arg-type]
    assert "demo" in SEQUENCE_DATASET_REGISTRY
    assert SEQUENCE_DATASET_REGISTRY["demo"].demo_only is True
    assert "demo" not in list_datasets()
    assert "demo" not in list_datasets(label_format="sequence")
