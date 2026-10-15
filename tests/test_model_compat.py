"""Old names for models, config fields and adversarial styles keep working."""

from __future__ import annotations

import json
import warnings

import pytest
import torch
from pydantic import ValidationError
from safetensors.torch import save_file

from acorn import load_pretrained
from acorn.data.registry import get_dataset
from acorn.data.sequence.registry import get_sequence_dataset
from acorn.models.registry import get_recipe, get_sequence_recipe
from acorn.pretrained import _fill
from acorn.train.config import AdvConfig, TrainConfig
from acorn.train.sequence.config import SequenceTrainConfig
from acorn.utils.legacy import remap_encoder_state_dict_keys

# ---------------------------------------------------------------------------
# Models: the encoder attribute used to be called ``monkey_encoder``.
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
    """The state dict as an earlier release saved it: ``monkey_encoder.`` prefix."""
    state = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("encoder."):
            name = "monkey_encoder." + name[len("encoder.") :]
        state[name] = tensor.detach().clone()
    return state


@pytest.mark.parametrize("build", [_multi_session_model, _sequence_model])
def test_state_dict_with_old_encoder_prefix_loads(build):
    reference = build(seed=0)
    old_state = _old_prefix_state(reference)
    assert any(k.startswith("monkey_encoder.") for k in old_state)
    assert not any(k.startswith("encoder.") for k in old_state)

    fresh = build(seed=1)
    assert any(
        not torch.equal(fresh.state_dict()[k], v)
        for k, v in reference.state_dict().items()
        if v.is_floating_point()
    )  # the seeds really produce different weights

    result = fresh.load_state_dict(old_state)
    assert not result.missing_keys and not result.unexpected_keys
    for name, tensor in reference.state_dict().items():
        assert torch.equal(fresh.state_dict()[name], tensor), name


def test_remap_encoder_state_dict_keys():
    state = {"monkey_encoder.cebra.a": 1, "encoder.cebra.b": 2, "_task_heads.nlp.w": 3}
    assert remap_encoder_state_dict_keys(state) == {
        "encoder.cebra.a": 1,
        "encoder.cebra.b": 2,
        "_task_heads.nlp.w": 3,
    }


@pytest.mark.parametrize("build", [_multi_session_model, _sequence_model])
def test_models_expose_the_encoder_attribute(build):
    model = build(seed=0)
    assert type(model.encoder).__name__ == "AcornEncoder"
    assert not hasattr(model, "monkey_encoder")


# ---------------------------------------------------------------------------
# Config: adversarial styles and field names.
# ---------------------------------------------------------------------------


def test_adv_style_legacy_values_map_to_new_ones():
    assert AdvConfig(style="bin").style == "channel"
    assert AdvConfig(style="cluster_pgd").style == "time_bin"
    for style in ("channel", "time_bin", "global", "oneshot"):
        assert AdvConfig(style=style).style == style
    assert AdvConfig().style == "channel"
    with pytest.raises(ValidationError):
        AdvConfig(style="pgd")


def test_train_config_accepts_old_field_names_and_dumps_new_ones():
    cfg = TrainConfig(dataset_keys=["iw_j"], ceb_out=32, ceb_hidden=128)
    assert (cfg.embedding_dim, cfg.hidden_dim) == (32, 128)
    dumped = cfg.model_dump()
    assert dumped["embedding_dim"] == 32 and dumped["hidden_dim"] == 128
    assert "ceb_out" not in dumped and "ceb_hidden" not in dumped
    assert TrainConfig(**dumped) == cfg
    assert TrainConfig(dataset_keys=["iw_j"], embedding_dim=32, hidden_dim=128) == cfg


def test_sequence_train_config_accepts_old_field_names_and_dumps_new_ones():
    cfg = SequenceTrainConfig(
        dataset_keys=["nlp21"], ceb_out=32, ceb_hidden=128, periodic_eval_every=7
    )
    assert (cfg.embedding_dim, cfg.hidden_dim, cfg.validation_every) == (32, 128, 7)
    dumped = cfg.model_dump()
    assert dumped["embedding_dim"] == 32
    assert dumped["hidden_dim"] == 128
    assert dumped["validation_every"] == 7
    assert not {"ceb_out", "ceb_hidden", "periodic_eval_every"} & set(dumped)
    assert SequenceTrainConfig(**dumped) == cfg


# ---------------------------------------------------------------------------
# Hugging Face packs: old config.json keys.
# ---------------------------------------------------------------------------


def test_fill_maps_old_keys_and_warns_only_about_unknown_ones():
    payload = {
        "format": "acorn",
        "mode": "sequence",
        "id": "pack",
        "weight_dtype": "bfloat16",  # pack metadata is not a config field and must not warn
        "recipe": "offset36_ctc",
        "datasets": ["nlp21"],
        "ceb_hidden": 16,
        "ceb_out": 8,
        "adv": {"enabled": True, "eps": 0.8, "style": "bin", "mystery": 3},
        "surprise": 1,
    }
    with pytest.warns(UserWarning) as recorded:
        cfg = _fill(SequenceTrainConfig, payload, device="cpu")
    warned = " ".join(str(w.message) for w in recorded)
    assert "surprise" in warned and "mystery" in warned  # unknown keys, top level and adv
    assert "weight_dtype" not in warned and "ceb_out" not in warned
    assert (cfg.dataset_keys, cfg.hidden_dim, cfg.embedding_dim) == (["nlp21"], 16, 8)
    assert cfg.adv.style == "channel"


def test_fill_is_silent_for_a_clean_pack_config():
    payload = {
        "format": "acorn",
        "mode": "multi",
        "id": "pack",
        "weight_dtype": "bfloat16",
        "datasets": ["iw_j"],
        "ceb_out": 8,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg = _fill(TrainConfig, payload, device="cpu")
    assert cfg.embedding_dim == 8


def test_load_pretrained_reads_a_pack_with_the_old_encoder_prefix_and_ceb_config(tmp_path):
    """A pack saved with ``monkey_encoder.`` weights and ``ceb_*`` config loads unchanged."""
    dataset = get_sequence_dataset("nlp21")
    torch.manual_seed(0)
    reference = get_sequence_recipe("offset36_ctc").build_multi(
        hidden_dim=8, embedding_dim=4, kernel=4, stride=2, hidden=8, layers=1, dropout=0.0
    )
    reference.add_session(
        dataset.key, dataset.expected_n_features, dataset.task_key, use_smooth=dataset.use_smooth
    )
    reference.add_task_head(dataset.task_key, dataset.num_classes)

    pack = tmp_path / "old-pack"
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
