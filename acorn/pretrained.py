"""Load ACORN Hub packs. Not Transformers ``AutoModel``."""

from __future__ import annotations

import inspect
import json
import warnings
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from acorn.data.registry import get_dataset
from acorn.data.sequence.registry import get_sequence_dataset
from acorn.models.registry import get_recipe, get_sequence_recipe
from acorn.train.config import AdvConfig, TrainConfig
from acorn.train.result import TrainResult
from acorn.train.sequence.config import SequenceTrainConfig
from acorn.utils.device import activate_torch_device, resolve_device

DEFAULT_HUB_REPO = "acorn-bci/acorn-weights"
# The default repository keeps the packs of this package on a branch of their own.
_HUB_REVISIONS = {DEFAULT_HUB_REPO: "acorn-standalone"}
_PACK_FILES = ("config.json", "metrics.json", "model.safetensors")
_SKIP_PARAMS = {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
# ``config.json`` entries that describe the pack itself, not the training configuration.
_PACK_METADATA_KEYS = frozenset({"format", "mode", "id", "weight_dtype"})
_PACK_CONFIG_RENAMES = {
    "ceb_out": "embedding_dim",
    "ceb_hidden": "hidden_dim",
    "datasets": "dataset_keys",
}
_PACK_ADV_STYLES = {"bin": "channel", "cluster_pgd": "time_bin"}
_PACK_SPLITS = {"periodic": "validation", "final": "test"}
_PACK_ENCODER_PREFIX = ("monkey_encoder.", "encoder.")


def load_pretrained(
    name: str,
    *,
    device: str = "auto",
    repo_id: str = DEFAULT_HUB_REPO,
) -> TrainResult:
    """Rebuild from Hub subfolder ``name`` or a local pack folder. Does not fetch neural recordings.

    ``config.json`` ``recipe`` selects the graph. Hub tensors are bfloat16 and loaded as fp32.
    ``plots`` stays empty. Entries of ``config.json`` that the configuration does not know are
    reported with a warning.
    """
    pack = Path(name)
    if not pack.is_dir():
        pack = _download_pack(name, repo_id)
    return _load_pack(pack, device)


def _download_pack(name: str, repo_id: str) -> Path:
    revision = _HUB_REVISIONS.get(repo_id)
    paths = [
        Path(hf_hub_download(repo_id, f"{name}/{filename}", revision=revision))
        for filename in _PACK_FILES
    ]
    return paths[0].parent


def _load_pack(pack: Path, device: str) -> TrainResult:
    payload = _pack_config(json.loads((pack / "config.json").read_text(encoding="utf-8")))
    metrics = _pack_metrics(json.loads((pack / "metrics.json").read_text(encoding="utf-8")))
    recipe = payload.get("recipe")
    if not recipe:
        raise ValueError("config.json has no recipe")
    if _is_sequence(recipe):
        cfg = _fill(SequenceTrainConfig, payload, device=device)
        model = _attach_sequence(_build_multi(get_sequence_recipe(cfg.recipe), cfg), cfg)
    else:
        cfg = _fill(TrainConfig, payload, device=device)
        model = _attach_timebin(_build_multi(get_recipe(cfg.recipe), cfg), cfg)
    torch_device = resolve_device(device)
    activate_torch_device(torch_device)
    state = load_file(str(pack / "model.safetensors"), device="cpu")
    state = {
        key: tensor.float() if tensor.is_floating_point() else tensor
        for key, tensor in state.items()
    }
    model.load_state_dict(_pack_state(state), strict=True)
    model.to(torch_device)
    model.eval()
    return TrainResult(model=model, metrics=metrics)


def _is_sequence(recipe: str) -> bool:
    try:
        get_sequence_recipe(recipe)
        return True
    except KeyError:
        get_recipe(recipe)
        return False


def _pack_config(payload: dict) -> dict:
    """Field names and values used by the published packs' ``config.json``, mapped to the configuration's."""
    out: dict = {}
    for key, value in payload.items():
        new = _PACK_CONFIG_RENAMES.get(key, key)
        if new == key or new not in payload:
            out[new] = value
    adv = out.get("adv")
    if isinstance(adv, dict) and adv.get("style") in _PACK_ADV_STYLES:
        out["adv"] = {**adv, "style": _PACK_ADV_STYLES[adv["style"]]}
    return out


def _pack_metrics(metrics: dict) -> dict:
    """Split names used by the published packs' ``metrics.json``, mapped to the current ones."""
    per_dataset = metrics.get("per_dataset")
    if not isinstance(per_dataset, dict):
        return metrics
    renamed = {
        key: {**row, "split": _PACK_SPLITS.get(row["split"], row["split"])}
        if isinstance(row, dict) and isinstance(row.get("split"), str)
        else row
        for key, row in per_dataset.items()
    }
    return {**metrics, "per_dataset": renamed}


def _pack_state(state: dict) -> dict:
    """Weight names used by the published packs, mapped to the model's."""
    old, new = _PACK_ENCODER_PREFIX
    return {(new + k[len(old) :] if k.startswith(old) else k): v for k, v in state.items()}


def _fill(cls, payload: dict, **overrides):
    """Build ``cls`` from a pack ``config.json``, warning on unknown keys."""
    data: dict = {}
    unknown: list[str] = []
    for key, value in payload.items():
        if key in cls.model_fields:
            data[key] = value
        elif key not in _PACK_METADATA_KEYS:
            unknown.append(key)
    if unknown:
        warnings.warn(
            f"Ignoring unknown config.json entries: {sorted(unknown)}",
            UserWarning,
            stacklevel=3,
        )
    if "adv" in data:
        data["adv"] = _adv(data["adv"])
    data.update(overrides)
    return cls.model_validate(data)


def _adv(raw: object) -> AdvConfig:
    if isinstance(raw, dict):
        unknown = sorted(set(raw) - set(AdvConfig.model_fields))
        if unknown:
            warnings.warn(
                f"Ignoring unknown config.json adv entries: {unknown}", UserWarning, stacklevel=4
            )
        return AdvConfig.model_validate(
            {key: raw[key] for key in AdvConfig.model_fields if key in raw and raw[key] is not None}
        )
    if raw is None:
        return AdvConfig()
    return AdvConfig(enabled=bool(raw))


def _build_multi(spec, cfg):
    kwargs = {
        name: getattr(cfg, name)
        for name, param in inspect.signature(spec.build_multi).parameters.items()
        if name != "self" and param.kind not in _SKIP_PARAMS and hasattr(cfg, name)
    }
    return spec.build_multi(**kwargs)


def _attach_sequence(model, cfg: SequenceTrainConfig):
    for key in cfg.dataset_keys:
        dataset = get_sequence_dataset(key)
        n_features = dataset.expected_n_features
        if n_features is None:
            raise ValueError(f"{key} has no expected_n_features")
        model.add_session(dataset.key, n_features, dataset.task_key, use_smooth=dataset.use_smooth)
        model.add_task_head(dataset.task_key, dataset.num_classes)
    return model


def _attach_timebin(model, cfg: TrainConfig, n_neurons_by_key: dict[str, int] | None = None):
    """Add one session per dataset; widths come from ``n_neurons_by_key`` before the spec."""
    for key in cfg.dataset_keys:
        dataset = get_dataset(key)
        n_neurons = (n_neurons_by_key or {}).get(key) or dataset.expected_n_neurons
        if n_neurons is None:
            raise ValueError(f"{key} has no expected_n_neurons")
        model.add_session(
            dataset.key, n_neurons, len(dataset.label_names), use_smooth=dataset.use_smooth
        )
    return model
