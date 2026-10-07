"""Load Acorn Hub packs. Not Transformers ``AutoModel``."""

from __future__ import annotations

import inspect
import json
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
_PACK_FILES = ("config.json", "metrics.json", "model.safetensors")
_SKIP_PARAMS = {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}


def load_pretrained(
    name: str,
    *,
    device: str = "auto",
    repo_id: str = DEFAULT_HUB_REPO,
) -> TrainResult:
    """Rebuild from Hub subfolder ``name`` or a local pack folder. Does not fetch neural recordings.

    ``config.json`` ``recipe`` selects the graph. Hub tensors are bfloat16 and loaded as fp32.
    ``plots`` stays empty.
    """
    pack = Path(name)
    if not pack.is_dir():
        pack = _download_pack(name, repo_id)
    return _load_pack(pack, device)


def _download_pack(name: str, repo_id: str) -> Path:
    paths = [Path(hf_hub_download(repo_id, f"{name}/{filename}")) for filename in _PACK_FILES]
    return paths[0].parent


def _load_pack(pack: Path, device: str) -> TrainResult:
    payload = json.loads((pack / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((pack / "metrics.json").read_text(encoding="utf-8"))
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
    model.load_state_dict(state, strict=True)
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


def _fill(cls, payload: dict, **overrides):
    data = {key: payload[key] for key in cls.model_fields if key in payload}
    if "dataset_keys" not in data and "datasets" in payload:
        data["dataset_keys"] = payload["datasets"]
    if "adv" in payload:
        data["adv"] = _adv(payload["adv"])
    data.update(overrides)
    return cls.model_validate(data)


def _adv(raw: object) -> AdvConfig:
    if isinstance(raw, dict):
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


def _attach_timebin(model, cfg: TrainConfig):
    for key in cfg.dataset_keys:
        dataset = get_dataset(key)
        n_neurons = dataset.expected_n_neurons
        if n_neurons is None:
            raise ValueError(f"{key} has no expected_n_neurons")
        model.add_session(
            dataset.key, n_neurons, len(dataset.label_names), use_smooth=dataset.use_smooth
        )
    return model
