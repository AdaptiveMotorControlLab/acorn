"""Loading Hub packs: local round-trips, config.json fields, weight names and the encoder attribute."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from acorn import load_pretrained
from acorn.data.registry import get_dataset
from acorn.data.sequence.loaders.demo import load_demo
from acorn.data.sequence.registry import get_sequence_dataset
from acorn.models.registry import get_recipe, get_sequence_recipe
from acorn.pretrained import DEFAULT_HUB_REPO, _fill, _pack_config, _pack_state
from acorn.train.config import AdvConfig, TrainConfig
from acorn.train.sequence.config import SequenceTrainConfig

# ---------------------------------------------------------------------------
# Local packs: round-trip helpers.
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Models: the encoder attribute.
# ---------------------------------------------------------------------------


def _multi_session_model(seed: int):
    torch.manual_seed(seed)
    model = get_recipe("offset36_gru").build_multi(hidden_dim=8, embedding_dim=4)
    spec = get_dataset("iw_j")
    model.add_session(
        spec.key, spec.expected_n_neurons or 24, len(spec.label_names), use_smooth=False
    )
    return model


def _sequence_model(seed: int):
    torch.manual_seed(seed)
    model = get_sequence_recipe("offset36_ctc").build_multi(
        hidden_dim=8, embedding_dim=4, kernel=4, stride=2, hidden=8, layers=1, dropout=0.0
    )
    model.add_session("nlp21", 5, "nlp", use_smooth=False)
    model.add_task_head("nlp", 7)
    return model


def _old_prefix_state(model) -> dict[str, torch.Tensor]:
    """The state dict with the ``monkey_encoder.`` prefix used by the published packs."""
    state = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("encoder."):
            name = "monkey_encoder." + name[len("encoder.") :]
        state[name] = tensor.detach().clone()
    return state


@pytest.mark.parametrize("build", [_multi_session_model, _sequence_model])
def test_models_expose_the_encoder_attribute(build):
    model = build(seed=0)
    assert type(model.encoder).__name__ == "AcornEncoder"
    assert not hasattr(model, "monkey_encoder")


# ---------------------------------------------------------------------------
# Hugging Face packs: config.json and weight names.
# ---------------------------------------------------------------------------


def test_pack_config_renames_fields_and_prefers_the_current_name():
    payload = {"ceb_out": 8, "ceb_hidden": 16, "datasets": ["nlp21"], "recipe": "r"}
    assert _pack_config(payload) == {
        "embedding_dim": 8,
        "hidden_dim": 16,
        "dataset_keys": ["nlp21"],
        "recipe": "r",
    }
    both = _pack_config({"ceb_out": 8, "embedding_dim": 4})
    assert both == {"embedding_dim": 4}
    assert "ceb_out" in payload  # the input is left alone


def test_pack_state_renames_only_the_encoder_prefix():
    state = {
        "monkey_encoder.cebra.a": 1,
        "encoder.cebra.b": 2,
        "ds_nlp21.w": 3,
        "_task_heads.nlp.w": 4,
    }
    assert _pack_state(state) == {
        "encoder.cebra.a": 1,
        "encoder.cebra.b": 2,
        "ds_nlp21.w": 3,
        "_task_heads.nlp.w": 4,
    }


def test_fill_warns_only_about_unknown_entries():
    payload = {
        "format": "acorn",
        "mode": "sequence",
        "id": "pack",
        "weight_dtype": "bfloat16",  # pack metadata is not a config field and must not warn
        "recipe": "offset36_ctc",
        "dataset_keys": ["nlp21"],
        "hidden_dim": 16,
        "embedding_dim": 8,
        "adv": {"enabled": True, "eps": 0.8, "style": "channel", "mystery": 3},
        "surprise": 1,
    }
    with pytest.warns(UserWarning) as recorded:
        cfg = _fill(SequenceTrainConfig, payload, device="cpu")
    warned = " ".join(str(w.message) for w in recorded)
    assert "surprise" in warned and "mystery" in warned  # unknown keys, top level and adv
    assert "weight_dtype" not in warned
    assert (cfg.dataset_keys, cfg.hidden_dim, cfg.embedding_dim) == (["nlp21"], 16, 8)
    assert cfg.adv.style == "channel"


def test_fill_is_silent_for_a_clean_pack_config():
    payload = {
        "format": "acorn",
        "mode": "multi",
        "id": "pack",
        "weight_dtype": "bfloat16",
        "dataset_keys": ["iw_j"],
        "embedding_dim": 8,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg = _fill(TrainConfig, payload, device="cpu")
    assert cfg.embedding_dim == 8


def test_released_pack_layout_loads(tmp_path):
    """A pack with ``monkey_encoder.`` weights and ``ceb_*`` config fields loads."""
    dataset = get_sequence_dataset("nlp21")
    torch.manual_seed(0)
    reference = get_sequence_recipe("offset36_ctc").build_multi(
        hidden_dim=8, embedding_dim=4, kernel=4, stride=2, hidden=8, layers=1, dropout=0.0
    )
    reference.add_session(
        dataset.key, dataset.expected_n_features, dataset.task_key, use_smooth=dataset.use_smooth
    )
    reference.add_task_head(dataset.task_key, dataset.num_classes)

    pack = tmp_path / "pack"
    pack.mkdir()
    state = {name: t.contiguous() for name, t in _old_prefix_state(reference).items()}
    save_file(state, str(pack / "model.safetensors"))
    config = {
        "format": "acorn",
        "mode": "sequence",
        "recipe": "offset36_ctc",
        "datasets": ["nlp21"],
        "ceb_hidden": 8,
        "ceb_out": 4,
        "kernel": 4,
        "stride": 2,
        "hidden": 8,
        "layers": 1,
        "dropout": 0.0,
        "adv": {"enabled": False},
    }
    (pack / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (pack / "metrics.json").write_text(json.dumps({"cer_mean": 0.25}), encoding="utf-8")

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*config.json.*")
        result = load_pretrained(str(pack), device="cpu")  # strict state-dict load inside
    assert result.model.session_keys == ["nlp21"]
    assert result.model.encoder.cebra.num_units == config["ceb_hidden"]
    for name, tensor in reference.state_dict().items():
        torch.testing.assert_close(result.model.state_dict()[name].float(), tensor.float())


# ---------------------------------------------------------------------------
# Local packs: round-trip tests.
# ---------------------------------------------------------------------------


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

    assert DEFAULT_HUB_REPO == "MLAdaptiveIntelligence/acorn-weights"

    def fake_download(repo_id, filename, **_kwargs):
        assert repo_id == DEFAULT_HUB_REPO
        assert filename.startswith("nlp21-acorn-noadv/")
        return str(pack / Path(filename).name)

    monkeypatch.setattr("acorn.pretrained.hf_hub_download", fake_download)
    result = load_pretrained("nlp21-acorn-noadv", device="cpu")
    assert result.metrics["cer_mean"] == 0.38
    assert result.model.hidden == 8
