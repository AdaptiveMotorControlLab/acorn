"""Local pack round-trip for ``load_pretrained`` (no Hub network)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from acorn import load_pretrained
from acorn.data.registry import get_dataset
from acorn.data.sequence.loaders.demo import load_demo
from acorn.data.sequence.registry import get_sequence_dataset
from acorn.models.registry import get_recipe, get_sequence_recipe
from acorn.pretrained import DEFAULT_HUB_REPO
from acorn.train.config import AdvConfig, TrainConfig
from acorn.train.sequence.config import SequenceTrainConfig


def _write_pack(pack: Path, cfg, model, metrics: dict) -> None:
    pack.mkdir(parents=True, exist_ok=True)
    state = {}
    for key, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        if value.is_floating_point():
            value = value.to(torch.bfloat16)
        state[key] = value
    save_file(state, str(pack / "model.safetensors"))
    payload = cfg.model_dump(mode="json")
    payload["datasets"] = payload.pop("dataset_keys")
    payload["format"] = "acorn"
    payload["weight_dtype"] = "bfloat16"
    (pack / "config.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (pack / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def _build_sequence(cfg: SequenceTrainConfig):
    spec = get_sequence_recipe(cfg.recipe)
    model = spec.build_multi(
        hidden_dim=cfg.hidden_dim,
        embedding_dim=cfg.embedding_dim,
        kernel=cfg.kernel,
        stride=cfg.stride,
        hidden=cfg.hidden,
        layers=cfg.layers,
        dropout=cfg.dropout,
        bidir=cfg.bidir,
    )
    for key in cfg.dataset_keys:
        dataset = get_sequence_dataset(key)
        model.add_session(
            dataset.key,
            dataset.expected_n_features,
            dataset.task_key,
            use_smooth=dataset.use_smooth,
        )
        model.add_task_head(dataset.task_key, dataset.num_classes)
    return model


def _build_timebin(cfg: TrainConfig):
    spec = get_recipe(cfg.recipe)
    model = spec.build_multi(hidden_dim=cfg.hidden_dim, embedding_dim=cfg.embedding_dim)
    for key in cfg.dataset_keys:
        dataset = get_dataset(key)
        model.add_session(
            dataset.key,
            dataset.expected_n_neurons,
            len(dataset.label_names),
            use_smooth=dataset.use_smooth,
        )
    return model


def _assert_close_state(loaded, original) -> None:
    loaded_sd = {key: tensor.detach().cpu() for key, tensor in loaded.state_dict().items()}
    original_sd = {
        key: tensor.detach().cpu().float() for key, tensor in original.state_dict().items()
    }
    assert loaded_sd.keys() == original_sd.keys()
    for key, tensor in loaded_sd.items():
        if original_sd[key].is_floating_point():
            torch.testing.assert_close(tensor, original_sd[key], rtol=1e-2, atol=1e-2)
            assert tensor.dtype == torch.float32
        else:
            assert torch.equal(tensor, original_sd[key])


def test_sequence_local_pack(tmp_path):
    cfg = SequenceTrainConfig(
        dataset_keys=["demo"],
        recipe="offset36_ctc",
        hidden=8,
        layers=1,
        kernel=4,
        stride=2,
        hidden_dim=16,
        embedding_dim=8,
        dropout=0.0,
        n_batch=1,
        batch_size=2,
        seed=0,
        adv=AdvConfig(enabled=True, eps=0.8, style="channel"),
        device="cpu",
    )
    torch.manual_seed(0)
    model = _build_sequence(cfg)
    pack = tmp_path / "demo-pack"
    _write_pack(pack, cfg, model, {"cer_mean": 0.25, "recipe": "offset36_ctc"})
    result = load_pretrained(str(pack), device="cpu")
    assert result.metrics["cer_mean"] == 0.25
    assert result.plots == {}
    _assert_close_state(result.model, model)
    session = load_demo()
    x = torch.as_tensor(session.train.features[0]).unsqueeze(0)
    logits, _out_len = result.model(x, torch.tensor([x.shape[1]]), "demo")
    assert logits.shape[-1] == session.num_classes


def test_timebin_local_pack(tmp_path):
    cfg = TrainConfig(
        dataset_keys=["iw_j"],
        recipe="offset36_gru",
        hidden_dim=16,
        embedding_dim=8,
        n_batch=1,
        n_decoder_batches=1,
        seed=0,
        adv=AdvConfig(enabled=False),
        device="cpu",
    )
    torch.manual_seed(0)
    model = _build_timebin(cfg)
    pack = tmp_path / "iw_j-pack"
    _write_pack(pack, cfg, model, {"r2_mean_seen_test": 0.5, "recipe": "offset36_gru"})
    result = load_pretrained(str(pack), device="cpu")
    assert result.metrics["r2_mean_seen_test"] == 0.5
    _assert_close_state(result.model, model)
    x = torch.randn(1, 40, get_dataset("iw_j").expected_n_neurons)
    embs, _out_len = result.model.encode(x, torch.tensor([40]), "iw_j")
    assert embs.shape[-1] == cfg.embedding_dim


def test_named_id_downloads_subdir(tmp_path, monkeypatch):
    cfg = SequenceTrainConfig(
        dataset_keys=["nlp21"],
        recipe="offset36_ctc",
        hidden=8,
        layers=1,
        kernel=4,
        stride=2,
        hidden_dim=16,
        embedding_dim=8,
        dropout=0.0,
        n_batch=1,
        batch_size=2,
        seed=0,
        adv=AdvConfig(enabled=False),
        device="cpu",
    )
    torch.manual_seed(1)
    model = _build_sequence(cfg)
    pack = tmp_path / "nlp21-acorn-noadv"
    _write_pack(pack, cfg, model, {"cer_mean": 0.38})

    def fake_download(repo_id, filename, **_kwargs):
        assert repo_id == DEFAULT_HUB_REPO
        assert filename.startswith("nlp21-acorn-noadv/")
        return str(pack / Path(filename).name)

    monkeypatch.setattr("acorn.pretrained.hf_hub_download", fake_download)
    result = load_pretrained("nlp21-acorn-noadv", device="cpu")
    assert result.metrics["cer_mean"] == 0.38
    assert result.model.hidden == 8
