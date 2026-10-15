"""Canonical dataset keys, paper names, and the normalizing resolver."""

from __future__ import annotations

import re

import pytest

from acorn import get_dataset, get_sequence_dataset, list_datasets
from acorn.data.aliases import LEGACY_DATASET_KEYS, is_legacy_dataset_key, normalize_dataset_key
from acorn.data.dataset_keys import validate_dataset_keys
from acorn.data.registry import DATASET_REGISTRY, dataset_paper_name
from acorn.data.sequence.registry import SEQUENCE_DATASET_REGISTRY
from acorn.train.config import TrainConfig
from acorn.train.sequence.config import SequenceTrainConfig

_PERICH_KEY = re.compile(r"^perich_(co|rt)_(c|j|t|m)_[1-9]\d*$")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("IW-J", "iw_j"),  # case and dash
        ("  Iw_J ", "iw_j"),  # surrounding whitespace
        ("jango", "iw_j"),  # legacy alias
        ("mihili_rt", "rt_m"),
        ("pop", "pg_p"),
        ("Speech24", "speech24"),  # language keys are case-folded too
        ("perich_m_rt_6", "perich_rt_m_6"),  # legacy Perich order (subject-task)
        ("CO-C 1", "perich_co_c_1"),  # paper display name
        ("hippo_achilles", "hippo_achilles"),
        ("chewie_co", "chewie_co"),  # download-only keys pass through
    ],
)
def test_normalize_dataset_key(raw, expected):
    assert normalize_dataset_key(raw) == expected


def test_normalization_is_idempotent_on_every_registered_key():
    for key in [*DATASET_REGISTRY, *SEQUENCE_DATASET_REGISTRY]:
        assert normalize_dataset_key(key) == key
        assert not is_legacy_dataset_key(key)


def test_legacy_alias_targets_are_registered():
    for old, new in LEGACY_DATASET_KEYS.items():
        assert is_legacy_dataset_key(old)
        assert new in DATASET_REGISTRY


def test_list_datasets_exposes_only_canonical_keys():
    keys = list_datasets()
    assert len(keys) == len(set(keys))
    for legacy in ("jango", "mihili_co", "mihili_rt", "pop", "perich_c_co_1"):
        assert legacy not in keys
    for key in ("iw_j", "co_m", "rt_m", "pg_p", "nlp10", "nlp21", "speech24", "speech45"):
        assert key in keys
    assert "chewie_co" not in keys
    assert "demo" not in keys
    perich = [k for k in keys if k.startswith("perich_")]
    assert len(perich) == 111
    assert all(_PERICH_KEY.match(k) for k in perich)
    assert all(normalize_dataset_key(k) == k for k in keys)


def test_paper_names_of_the_macaque_and_language_datasets():
    for key, paper_name in {
        "iw_j": "IW-J",
        "co_m": "CO-M",
        "rt_m": "RT-M",
        "pg_p": "PG-P",
    }.items():
        assert get_dataset(key).paper_name == paper_name
        assert dataset_paper_name(key) == paper_name
    for key, paper_name in {
        "nlp10": "NLP10",
        "nlp21": "NLP21",
        "speech24": "Speech24",
        "speech45": "Speech45",
    }.items():
        assert get_sequence_dataset(key).paper_name == paper_name
        assert dataset_paper_name(key) == paper_name


def test_perich_paper_names_are_task_subject_order():
    assert get_dataset("perich_co_c_1").paper_name == "CO-C 1"
    assert get_dataset("perich_rt_m_6").paper_name == "RT-M 6"
    assert get_dataset("perich_co_j_3").paper_name == "CO-J 3"
    # The on-disk folder keeps the SUBJECT-TASK name.
    assert get_dataset("perich_co_c_1").xds_name == "perich_co_c_1"


def test_paper_name_defaults_to_key():
    spec = DATASET_REGISTRY["iw_j"]
    bare = type(spec)(**{**spec.model_dump(), "paper_name": ""})
    assert bare.paper_name == "iw_j"


@pytest.mark.parametrize("alias", ["IW-J", "jango"])
def test_get_dataset_accepts_every_spelling(alias):
    spec = get_dataset(alias)
    assert spec.key == "iw_j"
    assert spec.xds_name == "Jango_ISO_2015_raw"  # the provider's folder name is unchanged


def test_getters_accept_perich_legacy_and_paper_names():
    assert get_dataset("perich_c_co_1").key == "perich_co_c_1"
    assert get_dataset("CO-C 1").key == "perich_co_c_1"
    assert get_sequence_dataset("NLP21").key == "nlp21"


def test_unknown_key_raises_a_key_error_that_lists_the_valid_keys():
    with pytest.raises(KeyError, match="nope") as err:
        get_dataset("nope")
    assert "iw_j" in err.value.args[0]
    with pytest.raises(KeyError, match="nope") as err:
        get_sequence_dataset("nope")
    assert "nlp21" in err.value.args[0]


def test_cross_family_lookups_say_which_api_to_use():
    with pytest.raises(KeyError, match="get_dataset"):
        get_sequence_dataset("IW-J")
    with pytest.raises(KeyError, match="get_sequence_dataset"):
        get_dataset("NLP21")


def test_validate_dataset_keys_returns_canonical_keys():
    assert validate_dataset_keys(["IW-J", "jango", "CO-M"], family="time_bin_aligned") == [
        "iw_j",
        "iw_j",
        "co_m",
    ]
    assert validate_dataset_keys(["NLP21", "Speech24"], family="sequence") == [
        "nlp21",
        "speech24",
    ]


def test_validate_dataset_keys_unknown_error_names_the_offending_key():
    with pytest.raises(ValueError, match="nope"):
        validate_dataset_keys(["iw_j", "nope"], family="time_bin_aligned")
    with pytest.raises(ValueError, match="nope"):
        validate_dataset_keys(["nope"], family="sequence")


def test_validate_dataset_keys_rejects_mixed_families_after_normalizing():
    with pytest.raises(ValueError, match="NLP21|nlp21"):
        validate_dataset_keys(["IW-J", "NLP21"], family="time_bin_aligned")
    with pytest.raises(ValueError, match="NLP21|nlp21"):
        validate_dataset_keys(["NLP21"], family="time_bin_aligned")


def test_train_configs_store_canonical_keys():
    cfg = TrainConfig(dataset_keys=["IW-J", "perich_c_co_1", "pop"])
    assert cfg.dataset_keys == ["iw_j", "perich_co_c_1", "pg_p"]
    assert cfg.to_legacy_dict()["dataset_keys"] == ["iw_j", "perich_co_c_1", "pg_p"]
    seq = SequenceTrainConfig(dataset_keys=["NLP21", "Speech24"])
    assert seq.dataset_keys == ["nlp21", "speech24"]


def test_train_config_rejects_an_unknown_key():
    with pytest.raises(ValueError, match="nope"):
        TrainConfig(dataset_keys=["nope"])
