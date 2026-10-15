"""``acorn.io``: ``save_run`` / ``load_run`` round trip."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from acorn.io import PLOT_DATA_DIRNAME, load_checkpoint, load_run, save_run
from acorn.models.registry import get_recipe
from acorn.train.result import TrainResult


def _model(seed: int):
    torch.manual_seed(seed)
    model = get_recipe("offset36_gru").build_multi(hidden_dim=16, embedding_dim=8)
    model.add_session("iw_j", 96, 7, use_smooth=False)
    return model


def _day_payload(rng: np.random.Generator, n_trials: int) -> dict:
    actual = np.empty(n_trials, dtype=object)
    pred = np.empty(n_trials, dtype=object)
    for i in range(n_trials):
        actual[i] = rng.normal(size=(10 + i, 7)).astype(np.float32)
        pred[i] = rng.normal(size=(10 + i, 7)).astype(np.float32)
    return {
        "actual_trials": actual,
        "pred_trials": pred,
        "r2_overall": np.float32(0.61),
        "r2_per_dim": rng.normal(size=7).astype(np.float32),
        "showcase_trial_idx": np.int32(2),
    }


def _result() -> TrainResult:
    rng = np.random.default_rng(0)
    decoder = torch.nn.Linear(8, 7)
    metrics = {
        "mode": "multi",
        "recipe": "offset36_gru",
        "datasets": ["iw_j"],
        "r2_mean_seen_test": 0.625,
        "per_dataset": {
            "iw_j": {
                "r2_train": 0.9,
                "r2_seen_test": 0.625,
                "r2_unseen": {1: 0.3, 2: 0.2},
                "r2_mean_unseen": 0.25,
                "r2_all_days": 0.375,
                "showcase_unseen_day": 19,
            }
        },
    }
    plots = {
        "iw_j": {
            "manifest": {
                "dataset_key": "iw_j",
                "seen_idx": 0,
                "unseen_idx": 19,
                "r2_seen_overall": 0.61,
                "r2_unseen_overall": 0.3,
                "label_names": ["a", "b"],
            },
            "seen": _day_payload(rng, 3),
            "unseen": _day_payload(rng, 4),
        }
    }
    return TrainResult(
        model=_model(0),
        decoders={"iw_j": decoder},
        metrics=metrics,
        history=[{"phase": "encoder", "step": 1, "loss": 1.5}, {"phase": "encoder", "step": 2}],
        plots=plots,
    )


def test_save_run_writes_new_file_names(tmp_path):
    out = save_run(_result(), tmp_path / "run")
    assert out == tmp_path / "run"
    for name in ("checkpoint.pt", "metrics.json", "history.jsonl", "decoder_iw_j_best.pt"):
        assert (out / name).is_file(), name
    plot_dir = out / "iw_j" / PLOT_DATA_DIRNAME
    assert sorted(p.name for p in plot_dir.iterdir()) == ["manifest.json", "seen.npz", "unseen.npz"]
    assert not (plot_dir / "day0.npz").exists()
    manifest = json.loads((plot_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "seen_idx" in manifest and "unseen_idx" in manifest
    assert not any("day0" in key or "dayk" in key for key in manifest)


def test_round_trip_is_numerically_exact(tmp_path):
    original = _result()
    run = save_run(original, tmp_path / "run")

    restored = load_run(run, model=_model(1))

    # metrics and history
    assert restored.metrics["r2_mean_seen_test"] == original.metrics["r2_mean_seen_test"]
    row = restored.metrics["per_dataset"]["iw_j"]
    assert row["r2_seen_test"] == 0.625
    assert row["r2_unseen"] == {"1": 0.3, "2": 0.2}  # JSON object keys are strings
    assert row["showcase_unseen_day"] == 19
    assert restored.history == original.history

    # weights loaded into the supplied model
    for name, tensor in original.model.state_dict().items():
        assert torch.equal(restored.model.state_dict()[name], tensor), name

    # plot payloads
    assert set(restored.plots) == {"iw_j"}
    got, want = restored.plots["iw_j"], original.plots["iw_j"]
    assert got["manifest"] == want["manifest"]
    for tag in ("seen", "unseen"):
        assert set(got[tag]) == set(want[tag])
        assert float(got[tag]["r2_overall"]) == float(want[tag]["r2_overall"])
        assert int(got[tag]["showcase_trial_idx"]) == 2
        np.testing.assert_array_equal(got[tag]["r2_per_dim"], want[tag]["r2_per_dim"])
        assert len(got[tag]["actual_trials"]) == len(want[tag]["actual_trials"])
        for a, b in zip(got[tag]["actual_trials"], want[tag]["actual_trials"], strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(got[tag]["pred_trials"], want[tag]["pred_trials"], strict=True):
            np.testing.assert_array_equal(a, b)


def test_load_run_without_model_returns_none_model_and_checkpoint_is_available(tmp_path):
    original = _result()
    run = save_run(original, tmp_path / "run")
    restored = load_run(run)
    assert restored.model is None
    assert restored.decoders == {}
    ckpt = load_checkpoint(run)
    assert ckpt["datasets"] == ["iw_j"]
    assert ckpt["recipe"] == "offset36_gru"
    for name, tensor in original.model.state_dict().items():
        assert torch.equal(ckpt["model"][name], tensor), name


def test_decoder_state_is_saved_and_matches(tmp_path):
    original = _result()
    run = save_run(original, tmp_path / "run")
    state = torch.load(run / "decoder_iw_j_best.pt", weights_only=True)
    for name, tensor in original.decoders["iw_j"].state_dict().items():
        assert torch.equal(state[name], tensor)


def test_sequence_export_round_trip(tmp_path):
    logits = [torch.randn(5, 4), torch.randn(7, 4)]
    bundle = {
        "logits": logits,
        "input_lengths": torch.tensor([5, 7]),
        "label_ids": [torch.tensor([1, 2]), torch.tensor([3])],
        "dataset_key": "nlp21",
        "task_key": "nlp",
        "session_key": "nlp21",
        "vocab": ["_", "a", "b", "c"],
        "blank_index": 0,
    }
    entry = {
        "dataset_key": "nlp21",
        "task_key": "nlp",
        "session_key": "nlp21",
        "vocab": ["_", "a", "b", "c"],
        "blank_index": 0,
        "has_transcripts": False,
    }
    export = {
        "schema": "acorn.ctc_export.v1.1",
        "datasets": [entry],
        "sessions": {"nlp21": bundle},
        "lm": {"cer": 0.12},
    }
    original = TrainResult(
        model=_model(0),
        metrics={"mode": "sequence", "datasets": ["nlp21"], "cer_mean": 0.2},
        plots={"export": export},
    )
    run = save_run(original, tmp_path / "run")
    assert (run / "ctc_export_manifest.json").is_file()
    assert (run / "nlp21_logits.pt").is_file()
    assert (run / "lm_metrics.json").is_file()

    restored = load_run(run)
    got = restored.plots["export"]
    assert got["schema"] == "acorn.ctc_export.v1.1"
    assert got["lm"] == {"cer": 0.12}
    assert got["datasets"][0]["session_key"] == "nlp21"
    loaded = got["sessions"]["nlp21"]
    for a, b in zip(loaded["logits"], logits, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(loaded["input_lengths"], torch.tensor([5, 7]))
    assert loaded["vocab"] == ["_", "a", "b", "c"]
    assert restored.metrics["cer_mean"] == 0.2


def test_load_run_rejects_a_directory_without_metrics(tmp_path):
    with pytest.raises(FileNotFoundError, match="metrics.json"):
        load_run(tmp_path)


# ---------------------------------------------------------------------------
# offset36_cebra: the sklearn CEBRA network travels in checkpoint.pt
# ---------------------------------------------------------------------------


def _cebra_model():
    model = get_recipe("offset36_cebra").build_multi(hidden_dim=8, embedding_dim=4)
    model.add_session("iw_j", 12, 2)
    return model


def _fit_cebra_result() -> tuple[TrainResult, torch.Tensor]:
    from acorn.train.cebra_fit import CebraFitTrainer

    torch.manual_seed(0)
    x = torch.randn(96, 12)
    model = _cebra_model()
    args = {"nBatch": 2, "hidden_dim": 8, "embedding_dim": 4, "batchSize": 16, "offset": 1}
    bundles = {"iw_j": {"train_x": x, "train_y": torch.randn(96, 2)}}
    CebraFitTrainer(model, bundles, torch.device("cpu"), {**args, "conditional": "time"}).run()
    model.eval()
    metrics = {"mode": "multi", "recipe": "offset36_cebra", "datasets": ["iw_j"]}
    return TrainResult(model=model, metrics=metrics), x


def test_cebra_fit_run_round_trips_through_save_and_load_run(tmp_path):
    original, x = _fit_cebra_result()
    state = original.model.state_dict()
    assert any(key.startswith("encoder_net.") for key in state)

    run = save_run(original, tmp_path / "run")
    ckpt = load_checkpoint(run)  # weights_only: the saved sizes are plain Python values
    assert ckpt["model"]["_extra_state"] == {
        "model_architecture": "offset36-model-more-dropout",
        "num_hidden_units": 8,
        "output_dimension": 4,
        "num_neurons": 12,
        "offset": [18, 18],
    }

    for fresh in (
        _cebra_model(),
        get_recipe("offset36_cebra").build_multi(hidden_dim=8, embedding_dim=4),
    ):
        restored = load_run(run, model=fresh).model
        assert restored is fresh
        for name, tensor in state.items():
            if torch.is_tensor(tensor):
                assert torch.equal(restored.state_dict()[name], tensor), name
        restored.eval()
        assert torch.equal(restored.transform(x, "iw_j"), original.model.transform(x, "iw_j"))
        windows = x[:40].T.unsqueeze(0)
        assert torch.equal(
            restored.encode_windows(windows, "iw_j"), original.model.encode_windows(windows, "iw_j")
        )
        # PGD needs gradients through the restored network
        emb = restored.transform(x.clone().requires_grad_(True), "iw_j")
        assert emb.requires_grad
        assert torch.equal(emb, original.model.transform(x, "iw_j"))


def test_cebra_fit_restored_model_supports_robustness_evaluation(tmp_path):
    from acorn.eval import evaluate_robustness
    from acorn.eval.decoder_probe import train_session_decoder
    from acorn.models.decoder_base import BaseGRUDecoder

    original, x = _fit_cebra_result()
    restored = load_run(save_run(original, tmp_path / "run"), model=_cebra_model()).model
    y = torch.randn(96, 2)
    decoder = train_session_decoder(
        restored,
        "iw_j",
        x,
        y,
        n_labels=2,
        device=torch.device("cpu"),
        n_steps=2,
        seed=0,
        use_val_checkpoint=False,
        decoder_cls=BaseGRUDecoder,
        embedding_dim=4,
        window_size=32,
    )
    result = TrainResult(model=restored, decoders={"iw_j": decoder})
    flags = [p.requires_grad for p in restored.parameters()]
    out = evaluate_robustness(result, "iw_j", data=(x, y), steps=2, seed=1)
    assert all(np.isfinite(out[k]) for k in ("clean", "gaussian", "pgd"))
    assert [p.requires_grad for p in restored.parameters()] == flags


def test_cebra_fit_load_accepts_tensors_only_state(tmp_path):
    """A pretrained-pack style state dict (no saved sizes) loads into an ``add_session`` model."""
    original, x = _fit_cebra_result()
    tensors = {k: v for k, v in original.model.state_dict().items() if torch.is_tensor(v)}
    fresh = _cebra_model()
    fresh.load_state_dict(tensors, strict=True)
    fresh.eval()
    assert torch.equal(fresh.transform(x, "iw_j"), original.model.transform(x, "iw_j"))
    with pytest.raises(ValueError, match="add_session"):
        get_recipe("offset36_cebra").build_multi(hidden_dim=8, embedding_dim=4).load_state_dict(
            tensors
        )


def test_cebra_fit_old_checkpoint_without_encoder_fails_clearly(tmp_path):
    """Runs saved before the encoder was registered have an empty model state dict."""
    run = save_run(_result(), tmp_path / "run")
    torch.save(
        {"mode": "multi", "recipe": "offset36_cebra", "model": {}, "datasets": ["iw_j"]},
        run / "checkpoint.pt",
    )
    with pytest.raises(ValueError, match="no CEBRA encoder weights"):
        load_run(run, model=_cebra_model())
