"""Artifacts written by earlier releases still load and are upgraded to the new names."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from acorn import load_pretrained, load_run
from acorn.data.registry import get_dataset
from acorn.models.registry import get_recipe
from acorn.utils.legacy import (
    normalize_metrics,
    normalize_plot_manifest,
    normalize_plot_payload,
    normalize_split_name,
    remap_dataset_state_dict_keys,
)

_OLD_TO_NEW_KEY = {"jango": "iw_j", "perich_c_co_1": "perich_co_c_1"}


def _old_metrics() -> dict:
    return {
        "mode": "multi",
        "recipe": "offset36_gru",
        "datasets": ["jango", "mihili_co"],
        "r2_mean_holdout": 0.5,
        "r2_mean_overall_all_days": 0.4,
        "session_adv_eps": {"jango": 0.5},
        "per_dataset": {
            "jango": {
                "dataset": "jango",
                "r2_train": 0.9,
                "r2_holdout": 0.6,
                "r2_other_days": {"1": 0.3, "2": 0.2},
                "r2_mean_other_days": 0.25,
                "r2_overall_all_days": 0.37,
                "dayk_idx": 19,
            },
            "mihili_co": {"dataset": "mihili_co", "r2_holdout": 0.4},
        },
    }


def test_normalize_metrics_renames_every_legacy_key():
    out = normalize_metrics(_old_metrics())
    assert out["datasets"] == ["iw_j", "co_m"]
    assert out["r2_mean_seen_test"] == 0.5
    assert out["r2_mean_all_days"] == 0.4
    assert out["session_adv_eps"] == {"iw_j": 0.5}
    assert set(out["per_dataset"]) == {"iw_j", "co_m"}
    row = out["per_dataset"]["iw_j"]
    assert row["dataset"] == "iw_j"
    assert row["r2_train"] == 0.9
    assert row["r2_seen_test"] == 0.6
    assert row["r2_unseen"] == {"1": 0.3, "2": 0.2}
    assert row["r2_mean_unseen"] == 0.25
    assert row["r2_all_days"] == 0.37
    assert row["showcase_unseen_day"] == 19
    assert out["per_dataset"]["co_m"]["r2_seen_test"] == 0.4
    blob = json.dumps(out)
    for old in ("holdout", "other_days", "overall_all_days", "dayk", "jango", "mihili"):
        assert old not in blob


def test_normalize_metrics_leaves_new_metrics_alone_and_does_not_mutate():
    old = _old_metrics()
    snapshot = json.dumps(old, sort_keys=True)
    once = normalize_metrics(old)
    assert json.dumps(old, sort_keys=True) == snapshot
    assert normalize_metrics(once) == once


def test_normalize_metrics_new_name_wins_over_legacy_duplicate():
    out = normalize_metrics({"r2_holdout": 0.1, "r2_seen_test": 0.9})
    assert out == {"r2_seen_test": 0.9}


def test_normalize_sequence_split_names():
    assert normalize_split_name("final") == "test"
    assert normalize_split_name("periodic") == "validation"
    assert normalize_split_name("test") == "test"
    out = normalize_metrics({"per_dataset": {"nlp21": {"cer": 0.1, "split": "final"}}})
    assert out["per_dataset"]["nlp21"]["split"] == "test"


def test_normalize_plot_payload_and_manifest():
    manifest = {
        "dataset_key": "jango",
        "day0_idx": 0,
        "dayk_idx": 19,
        "day0_label": 0,
        "dayk_label": 400,
        "r2_day0_overall": 0.6,
        "r2_dayk_overall": 0.3,
        "r2_day0_per_dim": [0.6],
        "r2_dayk_per_dim": [0.3],
        "bin_size": 0.05,
    }
    out = normalize_plot_manifest(manifest)
    assert out["dataset_key"] == "iw_j"
    assert out["seen_idx"] == 0 and out["unseen_idx"] == 19
    assert out["r2_seen_overall"] == 0.6 and out["r2_unseen_overall"] == 0.3
    assert out["bin_size"] == 0.05
    assert not any("day0" in k or "dayk" in k for k in out)
    payload = normalize_plot_payload({"manifest": manifest, "day0": {"a": 1}, "dayk": {"a": 2}})
    assert set(payload) == {"manifest", "seen", "unseen"}
    assert payload["unseen"] == {"a": 2}
    assert payload["manifest"]["unseen_idx"] == 19


def _build_model(keys: list[str], seed: int):
    torch.manual_seed(seed)
    model = get_recipe("offset36_gru").build_multi(hidden_dim=16, embedding_dim=8)
    for key in keys:
        spec = get_dataset(key)
        model.add_session(
            spec.key,
            spec.expected_n_neurons or 24,  # Perich sessions have no fixed channel count
            len(spec.label_names),
            use_smooth=spec.use_smooth,
        )
    return model


def _legacy_state(model) -> dict[str, torch.Tensor]:
    """The state dict as an earlier release saved it: ``ds_<legacy key>`` module names."""
    state = {}
    for name, tensor in model.state_dict().items():
        for new, old in ((v, k) for k, v in _OLD_TO_NEW_KEY.items()):
            name = name.replace(f"ds_{new}.", f"ds_{old}.")
        state[name] = tensor.detach().clone()
    return state


def test_remap_dataset_state_dict_keys():
    state = {"a.session_dict.ds_jango.weight": 1, "a.ds_perich_c_co_1.bias": 2, "b.ds_iw_j.w": 3}
    assert remap_dataset_state_dict_keys(state) == {
        "a.session_dict.ds_iw_j.weight": 1,
        "a.ds_perich_co_c_1.bias": 2,
        "b.ds_iw_j.w": 3,
    }


def test_state_dict_saved_with_legacy_keys_loads_into_model_built_with_new_keys():
    keys = ["iw_j", "perich_co_c_1"]
    reference = _build_model(keys, seed=0)
    old_state = _legacy_state(reference)
    assert any("ds_jango" in k for k in old_state)
    assert any("ds_perich_c_co_1" in k for k in old_state)
    assert not any("ds_iw_j" in k for k in old_state)

    fresh = _build_model(keys, seed=1)
    differs = any(
        not torch.equal(fresh.state_dict()[k], v)
        for k, v in reference.state_dict().items()
        if v.is_floating_point()
    )
    assert differs  # the seeds really produce different weights

    fresh.load_state_dict(old_state)
    for name, tensor in reference.state_dict().items():
        assert torch.equal(fresh.state_dict()[name], tensor), name


def test_legacy_load_hook_works_for_the_strict_module_load_too():
    keys = ["iw_j"]
    reference = _build_model(keys, seed=0)
    fresh = _build_model(keys, seed=1)
    backbone_ref = reference.encoder.cebra
    backbone_new = fresh.encoder.cebra
    legacy = {k.replace("ds_iw_j", "ds_jango"): v for k, v in backbone_ref.state_dict().items()}
    result = backbone_new.load_state_dict(legacy, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    for name, tensor in backbone_ref.state_dict().items():
        assert torch.equal(backbone_new.state_dict()[name], tensor), name


def test_load_pretrained_reads_a_legacy_pack(tmp_path: Path):
    """A pack with ``datasets: ['jango']``, ``ds_jango`` weights, and old metric names."""
    keys = ["iw_j"]
    reference = _build_model(keys, seed=0)
    pack = tmp_path / "legacy-pack"
    pack.mkdir()
    state = {}
    for name, tensor in _legacy_state(reference).items():
        value = tensor.contiguous()
        state[name] = value.to(torch.bfloat16) if value.is_floating_point() else value
    save_file(state, str(pack / "model.safetensors"))
    config = {
        "recipe": "offset36_gru",
        "datasets": ["jango"],
        "ceb_hidden": 16,
        "ceb_out": 8,
        "adv": {"enabled": False},
    }
    (pack / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (pack / "metrics.json").write_text(json.dumps(_old_metrics()), encoding="utf-8")

    result = load_pretrained(str(pack), device="cpu")
    assert result.metrics["datasets"] == ["iw_j", "co_m"]
    assert result.metrics["r2_mean_seen_test"] == 0.5
    assert "r2_mean_holdout" not in result.metrics
    assert result.model.session_keys == ["iw_j"]
    for name, tensor in reference.state_dict().items():
        if tensor.is_floating_point():
            torch.testing.assert_close(
                result.model.state_dict()[name], tensor.float(), rtol=1e-2, atol=1e-2
            )
        else:
            assert torch.equal(result.model.state_dict()[name], tensor)


def _write_old_run(run: Path) -> dict[str, np.ndarray]:
    """A run directory as an earlier release wrote it (``day0.npz`` / ``dayk.npz``)."""
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps(_old_metrics()), encoding="utf-8")
    (run / "history.jsonl").write_text('{"step": 1, "loss": 0.5}\n{"step": 2}\n', encoding="utf-8")
    plot_dir = run / "jango" / "plot_data"
    plot_dir.mkdir(parents=True)
    manifest = {"dataset_key": "jango", "day0_idx": 0, "dayk_idx": 19, "r2_dayk_overall": 0.3}
    (plot_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    arrays = {"r2_overall": np.float32(0.5), "r2_per_dim": np.arange(3, dtype=np.float32)}
    np.savez_compressed(plot_dir / "day0.npz", **arrays)
    np.savez_compressed(plot_dir / "dayk.npz", **{**arrays, "r2_overall": np.float32(0.25)})
    return arrays


def test_load_run_reads_old_style_run_directory(tmp_path: Path):
    run = tmp_path / "old_run"
    arrays = _write_old_run(run)

    result = load_run(run)

    assert result.model is None
    assert result.metrics["r2_mean_seen_test"] == 0.5
    assert result.metrics["per_dataset"]["iw_j"]["r2_seen_test"] == 0.6
    assert result.metrics["per_dataset"]["iw_j"]["r2_unseen"] == {"1": 0.3, "2": 0.2}
    assert result.metrics["datasets"] == ["iw_j", "co_m"]
    assert result.history == [{"step": 1, "loss": 0.5}, {"step": 2}]
    assert set(result.plots) == {"iw_j"}
    payload = result.plots["iw_j"]
    assert set(payload) == {"manifest", "seen", "unseen"}
    assert payload["manifest"]["dataset_key"] == "iw_j"
    assert payload["manifest"]["seen_idx"] == 0
    assert payload["manifest"]["unseen_idx"] == 19
    assert payload["manifest"]["r2_unseen_overall"] == 0.3
    assert float(payload["seen"]["r2_overall"]) == 0.5
    assert float(payload["unseen"]["r2_overall"]) == 0.25
    np.testing.assert_array_equal(payload["seen"]["r2_per_dim"], arrays["r2_per_dim"])
