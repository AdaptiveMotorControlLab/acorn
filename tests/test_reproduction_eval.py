"""``examples/reproduction/evaluate.py`` and ``load_run(config=...)`` on a tiny synthetic run.

No data, no training: a randomly initialised model and decoder are saved with ``save_run``,
reloaded through the public loader and scored on synthetic test sets.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
import torch

from acorn import TrainConfig, TrainResult
from acorn.io import load_run, save_run
from acorn.models.registry import get_recipe
from acorn.pretrained import _attach_timebin, _build_multi

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_REPRO = _EXAMPLES / "reproduction"
N_NEURONS, N_LABELS, EMB = 96, 7, 8  # iw_j: 96 neurons, 7 labels


@pytest.fixture(scope="module")
def mods():
    saved = list(sys.path)
    sys.path[:0] = [str(_REPRO), str(_EXAMPLES)]
    try:
        yield {n: importlib.import_module(n) for n in ("evaluate", "eval_noise")}
    finally:
        sys.path[:] = saved
        for name in ("evaluate", "eval_noise", "experiments"):
            sys.modules.pop(name, None)


def _config(recipe: str = "offset36_gru") -> TrainConfig:
    return TrainConfig(
        dataset_keys=["iw_j"], recipe=recipe, hidden_dim=16, embedding_dim=EMB, window=16
    )


def _saved_run(tmp_path, cfg: TrainConfig, model=None) -> Path:
    torch.manual_seed(0)
    spec = get_recipe(cfg.recipe)
    model = model or _attach_timebin(_build_multi(spec, cfg), cfg)
    # a decoder state of the right shape, saved by save_run like a fitted one
    run = tmp_path / "run"
    run.mkdir()
    probe = _decoder(spec, cfg)
    metrics = {"mode": "multi", "recipe": cfg.recipe, "datasets": ["iw_j"], "seed": cfg.seed}
    save_run(TrainResult(model=model, decoders={"iw_j": probe}, metrics=metrics), run)
    return run


def _decoder(spec, cfg):
    from acorn.eval.decoder_probe import resolve_probe_decoder

    cls, _ = resolve_probe_decoder(spec.decoder_cls, cfg.decoder_adv, cfg.mlp_decoder)
    return cls(
        embedding_dim=cfg.embedding_dim,
        hidden=512,
        n_labels=N_LABELS,
        device=torch.device("cpu"),
        window_size=cfg.window,
        **(spec.decoder_kwargs or {}),
    )


def _fake_data(monkeypatch):
    import acorn.eval as ev

    def load(key, **_):
        g = torch.Generator().manual_seed(1)
        return torch.randn(80, N_NEURONS, generator=g), torch.randn(80, N_LABELS, generator=g)

    monkeypatch.setattr(ev, "load_eval_data", load)


def test_load_run_with_config_rebuilds_model_and_decoders(tmp_path):
    cfg = _config()
    run = _saved_run(tmp_path, cfg)
    restored = load_run(run, config=cfg)
    saved = torch.load(run / "checkpoint.pt", weights_only=True)["model"]
    for name, tensor in restored.model.state_dict().items():
        assert torch.equal(tensor, saved[name]), name
    assert set(restored.decoders) == {"iw_j"}
    assert not restored.model.training and not restored.decoders["iw_j"].training
    with pytest.raises(ValueError, match="either model or config"):
        load_run(run, config=cfg, model=restored.model)


def test_load_run_with_config_reads_widths_when_spec_has_none(tmp_path, monkeypatch):
    """Perich-style specs lack expected_n_neurons: the width comes from the saved weights."""
    import acorn.pretrained as pretrained

    cfg = _config()
    run = _saved_run(tmp_path, cfg)
    real = pretrained.get_dataset("iw_j")
    blank = real.model_copy(update={"expected_n_neurons": None})
    monkeypatch.setattr(pretrained, "get_dataset", lambda key: blank)
    with pytest.raises(ValueError, match="no expected_n_neurons"):
        pretrained._attach_timebin(_build_multi(get_recipe(cfg.recipe), cfg), cfg)
    restored = load_run(run, config=cfg)
    saved = torch.load(run / "checkpoint.pt", weights_only=True)["model"]
    for name, tensor in restored.model.state_dict().items():
        assert torch.equal(tensor, saved[name]), name


def test_load_run_with_config_restores_a_cebra_estimator_run(tmp_path):
    """The sklearn CEBRA network travels in checkpoint.pt; no extra estimator file is written."""
    from acorn.train.cebra_fit import CebraFitTrainer

    cfg = _config("offset36_cebra")
    spec = get_recipe(cfg.recipe)
    torch.manual_seed(0)
    model = spec.build_multi(hidden_dim=cfg.hidden_dim, embedding_dim=cfg.embedding_dim)
    model.add_session("iw_j", N_NEURONS, N_LABELS)
    x = torch.randn(96, N_NEURONS)
    args = {"nBatch": 2, "hidden_dim": 16, "embedding_dim": EMB, "batchSize": 16, "offset": 1}
    bundles = {"iw_j": {"train_x": x, "train_y": torch.randn(96, N_LABELS)}}
    CebraFitTrainer(model, bundles, torch.device("cpu"), {**args, "conditional": "time"}).run()
    model.eval()
    run = _saved_run(tmp_path, cfg, model=model)
    assert sorted(p.name for p in run.iterdir() if "estimator" in p.name) == []
    restored = load_run(run, config=cfg)
    assert torch.equal(restored.model.transform(x, "iw_j"), model.transform(x, "iw_j"))
    assert "iw_j" in restored.decoders


def test_evaluate_run_scores_every_condition(tmp_path, monkeypatch, mods):
    cfg = _config()
    run = _saved_run(tmp_path, cfg)
    _fake_data(monkeypatch)
    out = mods["evaluate"].evaluate_run(
        run, config=cfg, sigma=0.75, eps=0.5, steps=2, noise_repeats=2
    )
    row = out["sessions"]["iw_j"]
    assert row["test_set"] == "seen test set"  # paper vocabulary
    assert set(row) == {"test_set", "clean", "noise", "pgd"}
    assert list(row["noise"]) == ["0.75"] and list(row["pgd"]) == ["0.5"]
    assert all(
        isinstance(v, float) for v in (row["clean"], *row["noise"].values(), *row["pgd"].values())
    )
    assert "day 0" not in json.dumps(out)


def test_evaluate_run_conditions_and_eps_grid(tmp_path, monkeypatch, mods):
    cfg = _config()
    run = _saved_run(tmp_path, cfg)
    _fake_data(monkeypatch)
    evaluate = mods["evaluate"]
    out = evaluate.evaluate_run(run, config=cfg, conditions=("pgd",), eps_grid=[0.0, 0.25], steps=2)
    row = out["sessions"]["iw_j"]
    assert set(row) == {"test_set", "pgd"} and list(row["pgd"]) == ["0.0", "0.25"]
    clean = evaluate.evaluate_run(run, config=cfg, conditions=("clean",))["sessions"]["iw_j"]
    assert row["pgd"]["0.0"] == pytest.approx(clean["clean"])  # eps 0 attack is the identity
    with pytest.raises(ValueError, match="conditions"):
        evaluate.evaluate_run(run, config=cfg, conditions=("adv",))
    with pytest.raises(ValueError, match="sessions"):
        evaluate.evaluate_run(run, config=cfg, sessions=["nope"])


def test_evaluate_main_writes_results_next_to_the_run(tmp_path, monkeypatch, mods):
    cfg = _config()
    run = _saved_run(tmp_path, cfg)
    _fake_data(monkeypatch)
    cfg_json = tmp_path / "config.json"
    cfg_json.write_text(cfg.model_dump_json())
    report = mods["evaluate"].main(
        [str(run), "--config-json", str(cfg_json), "--conditions", "clean", "--device", "cpu"]
    )
    assert json.loads((run / "robustness.json").read_text()) == report
    assert list(report["sessions"]["iw_j"]) == ["test_set", "clean"]


def test_noise_seed_schedules_match_the_historical_scripts(mods):
    seeds = mods["eval_noise"].gaussian_noise_seeds
    assert seeds(0.75, 20, "perich_single") == [i * 7 for i in range(20)]
    assert seeds(0.75, 20, "perich_multi") == list(range(7, 27))
    assert seeds(0.15, 3, "hippo_single") == [2, 3, 4]
    assert seeds(0.15, 3, "hippo_multi") == [1, 2, 3]
    with pytest.raises(ValueError, match="schedule"):
        seeds(0.5, 2, "nope")


def test_noise_schedule_follows_dataset_count_and_group(mods):
    schedule = mods["evaluate"].noise_schedule
    assert schedule(_config()) == "perich_single"  # motor runs follow the Perich scripts
    multi = TrainConfig(dataset_keys=["iw_j", "co_m"], recipe="offset36_gru")
    assert schedule(multi) == "perich_multi"


def test_score_result_noise_uses_the_selected_schedule_and_averages(mods, monkeypatch):
    from types import SimpleNamespace

    eval_noise = mods["eval_noise"]
    calls = []
    monkeypatch.setattr(
        eval_noise, "score_under_gaussian_noise", lambda *a, seed, **k: calls.append(seed) or seed
    )
    decoder = SimpleNamespace(parameters=lambda: iter([torch.nn.Parameter(torch.zeros(()))]))
    result = SimpleNamespace(model=None, decoders={"s": decoder})
    got = eval_noise.score_result_noise(
        result, {"s": 0}, {"s": 0}, [0.75], n_repeats=3, seed_schedule="perich_multi"
    )
    assert calls == [7, 8, 9] and got["s"][0.75] == 8.0
