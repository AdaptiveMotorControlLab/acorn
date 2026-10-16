"""The ``examples/reproduction/`` experiments, CLI and evaluator: no GPU, data or training.

``tests/data/reproduction_configs.json`` pins the resolved config of every experiment at its default
seed. Change an experiment's settings only together with
that file (regenerate it with ``python tests/test_reproduction.py --write-golden``).
"""

from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path

import pytest

import acorn
from acorn import SequenceTrainConfig, TrainConfig

_REPO = Path(__file__).resolve().parents[1]
_REPRO = _REPO / "examples" / "reproduction"
_EXAMPLES = _REPO / "examples"
_MODULES = ("experiments", "run", "evaluate")
_GOLDEN = _REPO / "tests" / "data" / "reproduction_configs.json"


@pytest.fixture(scope="module")
def mods():
    """Import the reproduction modules the way the scripts do (examples/ is not a package)."""
    saved = list(sys.path)
    sys.path[:0] = [str(_REPRO), str(_EXAMPLES)]
    try:
        yield {name: importlib.import_module(name) for name in _MODULES}
    finally:
        sys.path[:] = saved
        for name in _MODULES:
            sys.modules.pop(name, None)


@pytest.fixture
def experiments(mods):
    return mods["experiments"]


@pytest.fixture
def run(mods):
    return mods["run"]


def _forbid_training(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("train_model must not be called")

    monkeypatch.setattr(acorn, "train_model", boom)


def _all(experiments):
    return list(experiments.EXPERIMENTS.values())


# --------------------------------------------------------------------------- registry
def test_ids_unique_and_kebab_case(experiments):
    ids = experiments.ids()
    assert len(ids) == len(set(ids)) == len(experiments.EXPERIMENTS) > 0
    assert all(re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", i) for i in ids)


def test_families_cover_paper(experiments):
    assert {r.family for r in _all(experiments)} == {"language", "motor", "perich"}
    assert set(experiments.FAMILIES) == {"language", "motor", "perich"}
    for family in experiments.FAMILIES:
        assert experiments.ids(family)


def test_every_experiment_builds_validated_config_with_seed(experiments):
    for r in _all(experiments):
        cfg = r.build(7)
        want = SequenceTrainConfig if r.family == "language" else TrainConfig
        assert isinstance(cfg, want), r.id
        assert cfg.seed == 7, r.id
        assert cfg.dataset_keys == list(r.datasets), r.id
        # re-validation through pydantic accepts the built config
        type(cfg).model_validate(cfg.model_dump())


def test_default_seed_used_by_get(experiments):
    r = experiments.get("macaque-iwj-acorn")
    assert r.default_seed == 42 and r.build(r.default_seed).seed == 42


def test_language_knobs(experiments):
    for r in _all(experiments):
        if r.family != "language":
            continue
        cfg = r.build(0)
        assert cfg.n_batch == experiments.PAPER_LANGUAGE_STEPS, r.id
        if "cebra" in r.id:
            assert cfg.adv.enabled is False, r.id
        elif r.id.endswith("acorn-rn"):
            assert cfg.adv.enabled and cfg.adv.style == "gaussian", r.id
        else:
            assert cfg.adv.enabled and cfg.adv.style == "channel", r.id


def test_motor_knobs(experiments):
    for r in _all(experiments):
        if r.family != "motor":
            continue
        cfg = r.build(42)
        assert cfg.n_batch == experiments.PAPER_MOTOR_STEPS, r.id
        assert cfg.n_decoder_batches == experiments.PAPER_MOTOR_DECODER_STEPS, r.id
        if r.id.endswith(("acorn-rn", "multi-rn")):
            assert cfg.random_l2_noise is True and cfg.adv.enabled is False, r.id
        else:
            assert cfg.random_l2_noise is False and cfg.adv.enabled is True, r.id


def test_perich_paper_steps(experiments):
    expected = {
        "perich-acorn": experiments.PERICH_ACORN_STEPS,
        "perich-cebra": experiments.PERICH_CEBRA_STEPS,
        "perich-acorn-multi": experiments.PAPER_PERICH_MULTI_STEPS,
        "perich-acorn-multi-rn": experiments.PAPER_PERICH_MULTI_STEPS,
    }
    for rid, steps in expected.items():
        cfg = experiments.get(rid).build(0)
        assert cfg.n_batch == steps, rid
        assert cfg.n_decoder_batches == experiments.PERICH_DECODER_STEPS, rid
    assert experiments.get("perich-cebra").build(0).adv.enabled is False


def test_scale_steps(experiments):
    cfg = experiments.get("macaque-iwj-acorn").build(42)
    half = experiments.scale_steps(cfg, 0.5)
    assert half.n_batch == cfg.n_batch // 2
    assert half.n_decoder_batches == cfg.n_decoder_batches // 2
    assert experiments.scale_steps(cfg, 1.0) is cfg
    tiny = experiments.scale_steps(cfg, 1e-9)
    assert tiny.n_batch == 1 and tiny.n_decoder_batches == 1
    lang = experiments.scale_steps(experiments.get("nlp21-acorn").build(0), 0.01)
    assert lang.n_batch == experiments.PAPER_LANGUAGE_STEPS // 100
    assert experiments.scale_steps(experiments.get("nlp21-acorn").build(0), 1e-9).n_batch == 1


def test_get_unknown_raises_helpful(experiments):
    with pytest.raises(KeyError, match="run.py list"):
        experiments.get("nope")


def _resolved(experiments) -> dict:
    return {
        r.id: {
            "default_seed": r.default_seed,
            "config_type": type(r.build(r.default_seed)).__name__,
            "config": r.build(r.default_seed).model_dump(mode="json"),
        }
        for r in _all(experiments)
    }


def test_configs_match_golden(experiments):
    golden = json.loads(_GOLDEN.read_text())
    got = _resolved(experiments)
    assert sorted(got) == sorted(golden)
    for rid, entry in got.items():
        assert entry == golden[rid], rid


if __name__ == "__main__" and "--write-golden" in sys.argv:
    sys.path[:0] = [str(_REPRO), str(_EXAMPLES)]
    _GOLDEN.parent.mkdir(exist_ok=True)
    _GOLDEN.write_text(
        json.dumps(_resolved(importlib.import_module("experiments")), indent=1, sort_keys=True)
        + "\n"
    )


# --------------------------------------------------------------------------- CLI
def test_list_prints_every_id(run, experiments, capsys):
    run.main(["list"])
    out = capsys.readouterr().out
    for rid in experiments.ids():
        assert rid in out


def test_list_family_filter(run, experiments, capsys):
    run.main(["list", "--family", "motor"])
    out = capsys.readouterr().out
    for rid in experiments.ids("motor"):
        assert rid in out
    for rid in experiments.ids("language") + experiments.ids("perich"):
        assert rid not in out


def test_help_exits_zero(run, capsys):
    with pytest.raises(SystemExit) as e:
        run.main(["--help"])
    assert e.value.code == 0
    assert "list" in capsys.readouterr().out


def test_dry_run_prints_config_without_training(run, experiments, monkeypatch, capsys):
    _forbid_training(monkeypatch)
    assert run.main(["run", "nlp21-acorn", "--dry-run", "--seed", "3"]) in (None, 0)
    out = capsys.readouterr().out
    assert "nlp21-acorn" in out and "seed     3" in out
    assert f"{experiments.PAPER_LANGUAGE_STEPS:,}" in out
    assert '"seed": 3' in out


def test_dry_run_steps_scale(run, monkeypatch, capsys):
    _forbid_training(monkeypatch)
    run.main(["run", "macaque-iwj-acorn", "--dry-run", "--steps-scale", "0.01"])
    out = capsys.readouterr().out
    assert "300 encoder steps" in out and "300 decoder steps" in out
    assert "x 0.01" in out


def test_unknown_experiment_fails_helpfully(run):
    with pytest.raises((SystemExit, KeyError)) as e:
        run.main(["run", "no-such-experiment", "--dry-run"])
    assert "no-such-experiment" in str(e.value) or "unknown experiment" in str(e.value)
    if isinstance(e.value, SystemExit):
        assert e.value.code not in (0, None)


def test_run_writes_experiment_json(run, mods, monkeypatch, tmp_path, capsys):
    seen = {}

    def fake_train(cfg):
        seen["cfg"] = cfg
        return "result"

    saved = {}
    monkeypatch.setattr(acorn, "train_model", fake_train)
    common = importlib.import_module("_common")
    monkeypatch.setattr(common, "maybe_save", lambda res, d: saved.update(res=res, dir=d))
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    run.main(["run", "perich-acorn", "--output-dir", str(out_dir), "--steps-scale", "0.01"])
    info = json.loads((out_dir / run.experiments.EXPERIMENT_FILE).read_text())
    assert info == {"experiment": "perich-acorn", "seed": 0, "steps_scale": 0.01}
    assert saved == {"res": "result", "dir": str(out_dir)}
    assert seen["cfg"].n_batch == 25


def test_run_without_output_dir_writes_nothing(run, monkeypatch, tmp_path):
    monkeypatch.setattr(acorn, "train_model", lambda cfg: "result")
    common = importlib.import_module("_common")
    monkeypatch.setattr(common, "maybe_save", lambda *a: None)
    monkeypatch.chdir(tmp_path)
    run.main(["run", "nlp10-cebra", "--steps-scale", "0.001"])
    assert list(tmp_path.iterdir()) == []


_ID = re.compile(r"`([a-z0-9]+(?:-[a-z0-9]+)+)`")


def test_docs_catalog_lists_exactly_the_registry_ids(experiments):
    docs = set(_ID.findall((_REPO / "docs" / "reproduce.md").read_text()))
    assert docs == set(experiments.ids())


def test_reproduction_readme_has_no_stale_ids(experiments):
    text = (_REPRO / "README.md").read_text()
    assert set(_ID.findall(text)) <= set(experiments.ids())


def test_run_evaluate_rejects_language_experiments(run, monkeypatch):
    _forbid_training(monkeypatch)
    with pytest.raises(SystemExit, match="CER"):
        run.main(["run", "nlp21-acorn", "--evaluate", "--output-dir", "x"])


def test_run_evaluate_rescores_saved_run(run, monkeypatch, tmp_path):
    monkeypatch.setattr(acorn, "train_model", lambda cfg: "result")
    common = importlib.import_module("_common")
    monkeypatch.setattr(common, "maybe_save", lambda *a: None)
    called = []
    monkeypatch.setattr(run, "_eval", called.append)
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    run.main(
        ["run", "perich-acorn", "--steps-scale", "0.01", "--output-dir", str(out_dir), "--evaluate"]
    )
    assert called == [[str(out_dir)]]


# --------------------------------------------------------------------------- evaluate
def test_evaluate_parser_and_help(mods, capsys):
    ev = mods["evaluate"]
    with pytest.raises(SystemExit) as e:
        ev.main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "--sigma" in out and "--eps" in out


def test_evaluate_missing_experiment_json(mods, tmp_path):
    with pytest.raises(FileNotFoundError, match="experiment.json"):
        mods["evaluate"].read_config(tmp_path)


def test_eval_dispatch_from_run(run, capsys):
    with pytest.raises(SystemExit) as e:
        run.main(["eval", "--help"])
    assert e.value.code == 0
    assert "--sigma" in capsys.readouterr().out


def test_catalog_test_does_not_collect_reproduction():
    # tests/test_examples_catalog.py globs examples/*.py only, so the subfolder is skipped
    assert not list(_EXAMPLES.glob("*.py")) or all(
        p.parent == _EXAMPLES for p in _EXAMPLES.glob("*.py")
    )
    assert not any("reproduction" in str(p) for p in _EXAMPLES.glob("*.py"))
