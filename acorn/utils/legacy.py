"""Helpers that read artifacts written by earlier releases.

Older runs, pretrained packs, and checkpoints used different names for dataset
keys, metrics, and plot payloads. The functions here upgrade them to the
current vocabulary so the rest of the package only ever sees the new names:

* dataset keys: ``jango`` -> ``iw_j``, ``perich_c_co_1`` -> ``perich_co_c_1`` ...
* metric keys: ``r2_holdout`` -> ``r2_seen_test``, ``r2_other_days`` -> ``r2_unseen`` ...
* plot payloads: ``day0`` / ``dayk`` -> ``seen`` / ``unseen``
* state dicts: ``ds_jango`` -> ``ds_iw_j`` module names, ``monkey_encoder.`` -> ``encoder.``
* config: ``ceb_out`` / ``ceb_hidden`` / ``periodic_eval_every`` -> ``embedding_dim`` /
  ``hidden_dim`` / ``validation_every``; adversarial styles ``bin`` / ``cluster_pgd`` ->
  ``channel`` / ``time_bin``

All helpers return new objects and never mutate their input, except the
``torch`` load hooks (:func:`dataset_key_state_dict_pre_hook`,
:func:`encoder_prefix_state_dict_pre_hook`), which edit the dict they are given
in place by design.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from acorn.data.aliases import (
    LEGACY_DATASET_KEYS,
    is_legacy_dataset_key,
    normalize_dataset_key,
)

__all__ = [
    "ADV_STYLES",
    "LEGACY_ADV_STYLES",
    "LEGACY_CONFIG_KEYS",
    "LEGACY_DATASET_KEYS",
    "LEGACY_MANIFEST_KEYS",
    "LEGACY_METRIC_KEYS",
    "LEGACY_PLOT_TAGS",
    "dataset_key_state_dict_pre_hook",
    "encoder_prefix_state_dict_pre_hook",
    "normalize_adv_style",
    "normalize_dataset_key",
    "normalize_metrics",
    "normalize_plot_manifest",
    "normalize_plot_payload",
    "normalize_split_name",
    "register_dataset_key_remap",
    "register_encoder_prefix_remap",
    "remap_dataset_state_dict_keys",
    "remap_encoder_state_dict_keys",
]

#: Old training-config field name -> current field name (also read from saved ``config.json``).
LEGACY_CONFIG_KEYS: dict[str, str] = {
    "ceb_out": "embedding_dim",
    "ceb_hidden": "hidden_dim",
    "periodic_eval_every": "validation_every",
}

#: Current adversarial PGD geometries (``AdvConfig.style``).
ADV_STYLES: frozenset[str] = frozenset({"channel", "global", "oneshot", "time_bin"})

#: Old adversarial style -> current style.
LEGACY_ADV_STYLES: dict[str, str] = {"bin": "channel", "cluster_pgd": "time_bin"}


def normalize_adv_style(style: str) -> str:
    """Map a legacy adversarial style (``bin`` / ``cluster_pgd``) to its current name."""
    return LEGACY_ADV_STYLES.get(style, style)


#: Old metric key -> current metric key (time-binned decoder evaluation).
LEGACY_METRIC_KEYS: dict[str, str] = {
    "r2_holdout": "r2_seen_test",
    "r2_other_days": "r2_unseen",
    "r2_mean_other_days": "r2_mean_unseen",
    "r2_overall_all_days": "r2_all_days",
    "r2_mean_holdout": "r2_mean_seen_test",
    "r2_mean_overall_all_days": "r2_mean_all_days",
    "dayk_idx": "showcase_unseen_day",
}

#: Old plot-payload tag -> current tag (also the ``<tag>.npz`` file stem).
LEGACY_PLOT_TAGS: dict[str, str] = {"day0": "seen", "dayk": "unseen"}

#: Old plot manifest key -> current manifest key.
LEGACY_MANIFEST_KEYS: dict[str, str] = {
    "day0_idx": "seen_idx",
    "dayk_idx": "unseen_idx",
    "day0_label": "seen_label",
    "dayk_label": "unseen_label",
    "day0_filename": "seen_filename",
    "dayk_filename": "unseen_filename",
    "r2_day0_overall": "r2_seen_overall",
    "r2_dayk_overall": "r2_unseen_overall",
    "r2_day0_per_dim": "r2_seen_per_dim",
    "r2_dayk_per_dim": "r2_unseen_per_dim",
}

#: Old sequence ``split`` value -> current value.
_LEGACY_SPLIT_NAMES = {"periodic": "validation", "final": "test"}

# Metric entries whose mapping keys are dataset keys.
_DATASET_KEYED_MAPPINGS = frozenset({"per_dataset", "session_adv_eps"})


def normalize_split_name(name: str) -> str:
    """Map a legacy sequence split name (``periodic`` / ``final``) to the new one."""
    return _LEGACY_SPLIT_NAMES.get(name, name)


def normalize_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Upgrade a ``metrics.json`` style mapping to the current key names.

    Renames legacy metric keys (see :data:`LEGACY_METRIC_KEYS`), normalizes
    dataset keys found under ``datasets``, ``dataset`` and the dataset-keyed
    mappings (``per_dataset``, ``session_adv_eps``), maps legacy ``split``
    values, and recurses into nested mappings. A key that already uses the new
    name wins over a legacy duplicate. Unknown keys are passed through.
    """
    out: dict[str, Any] = {}
    for raw_key, value in metrics.items():
        key = LEGACY_METRIC_KEYS.get(raw_key, raw_key)
        if key in out and raw_key != key:
            continue  # the new-name entry was already written
        if key in _DATASET_KEYED_MAPPINGS and isinstance(value, Mapping):
            value = {
                normalize_dataset_key(k) if isinstance(k, str) else k: _normalize_value(v)
                for k, v in value.items()
            }
        elif key == "datasets" and isinstance(value, (list, tuple)):
            value = [normalize_dataset_key(k) if isinstance(k, str) else k for k in value]
        elif key == "dataset" and isinstance(value, str):
            value = normalize_dataset_key(value)
        elif key == "split" and isinstance(value, str):
            value = normalize_split_name(value)
        else:
            value = _normalize_value(value)
        out[key] = value
    return out


def _normalize_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return normalize_metrics(value)
    return value


def normalize_plot_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Rename legacy ``day0_*`` / ``dayk_*`` manifest keys and the dataset key."""
    out: dict[str, Any] = {}
    for raw_key, value in manifest.items():
        key = LEGACY_MANIFEST_KEYS.get(raw_key, raw_key)
        if key in out and raw_key != key:
            continue
        if key == "dataset_key" and isinstance(value, str):
            value = normalize_dataset_key(value)
        out[key] = value
    return out


def normalize_plot_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Rename a legacy plot payload (``day0`` / ``dayk`` / old manifest keys)."""
    out: dict[str, Any] = {}
    for raw_key, value in payload.items():
        key = LEGACY_PLOT_TAGS.get(raw_key, raw_key)
        if key in out and raw_key != key:
            continue
        if key == "manifest" and isinstance(value, Mapping):
            value = normalize_plot_manifest(value)
        out[key] = value
    return out


# ---------------------------------------------------------------------------
# State dicts: per-dataset module names embed the dataset key (``ds_<key>``).
# ---------------------------------------------------------------------------

_DS_PREFIX = "ds_"


def _remap_key(key: str) -> str:
    parts = key.split(".")
    for i, part in enumerate(parts):
        if part.startswith(_DS_PREFIX) and is_legacy_dataset_key(part[len(_DS_PREFIX) :]):
            parts[i] = _DS_PREFIX + normalize_dataset_key(part[len(_DS_PREFIX) :])
    return ".".join(parts)


def remap_dataset_state_dict_keys(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Rename ``ds_<legacy key>`` module names to ``ds_<canonical key>``.

    ``session_dict.ds_jango.weight`` becomes ``session_dict.ds_iw_j.weight``.
    Keys that already use canonical dataset keys are left alone.
    """
    return {_remap_key(k): v for k, v in state_dict.items()}


def dataset_key_state_dict_pre_hook(
    state_dict: dict[str, Any],
    prefix: str,
    local_metadata: Any,
    strict: bool,
    missing_keys: list[str],
    unexpected_keys: list[str],
    error_msgs: list[str],
) -> None:
    """``torch`` load hook that renames legacy ``ds_<key>`` entries in place."""
    for key in [k for k in state_dict if k.startswith(prefix)]:
        new_key = _remap_key(key)
        if new_key != key:
            state_dict[new_key] = state_dict.pop(key)


def register_dataset_key_remap(module: Any) -> None:
    """Make ``module.load_state_dict`` accept legacy ``ds_<key>`` names.

    Call this on the module that owns the per-dataset ``ModuleDict`` entries.
    """
    module._register_load_state_dict_pre_hook(dataset_key_state_dict_pre_hook)


# ---------------------------------------------------------------------------
# State dicts: the encoder used to live under the attribute ``monkey_encoder``.
# ---------------------------------------------------------------------------

_OLD_ENCODER_ATTR = "monkey_encoder."
_NEW_ENCODER_ATTR = "encoder."


def remap_encoder_state_dict_keys(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Rename a leading ``monkey_encoder.`` prefix to ``encoder.``.

    ``monkey_encoder.cebra.first_net.1.weight`` becomes ``encoder.cebra.first_net.1.weight``.
    """
    return {
        (
            _NEW_ENCODER_ATTR + k[len(_OLD_ENCODER_ATTR) :]
            if k.startswith(_OLD_ENCODER_ATTR)
            else k
        ): v
        for k, v in state_dict.items()
    }


def encoder_prefix_state_dict_pre_hook(
    state_dict: dict[str, Any],
    prefix: str,
    local_metadata: Any,
    strict: bool,
    missing_keys: list[str],
    unexpected_keys: list[str],
    error_msgs: list[str],
) -> None:
    """``torch`` load hook that renames ``<prefix>monkey_encoder.*`` entries in place."""
    old = prefix + _OLD_ENCODER_ATTR
    for key in [k for k in state_dict if k.startswith(old)]:
        state_dict[prefix + _NEW_ENCODER_ATTR + key[len(old) :]] = state_dict.pop(key)


def register_encoder_prefix_remap(module: Any) -> None:
    """Make ``module.load_state_dict`` accept the old ``monkey_encoder.`` prefix.

    Call this on the model that owns the ``encoder`` attribute.
    """
    module._register_load_state_dict_pre_hook(encoder_prefix_state_dict_pre_hook)
