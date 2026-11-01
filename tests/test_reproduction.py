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
_MODULES = ("experiments", "run", "evaluate")
_EXPECTED_IDS = [
    *(
        f"{d}-{m}"
        for d in ("nlp10", "nlp21", "speech24", "speech45")
        for m in ("acorn", "acorn-rn", "acorn-offset10")
    ),
    "language-acorn-multi",
    *(
        f"macaque-{d}-{m}"
        for d in ("com", "rtm", "iwj", "pgp")
        for m in ("acorn", "acorn-rn", "acorn-offset10")
    ),
    "macaque-acorn-multi",
    "perich-acorn",
    "perich-acorn-selfsup",
    "perich-acorn-multi",
    "perich-acorn-multi-selfsup",
]
_GOLDEN = _REPO / "tests" / "data" / "reproduction_configs.json"


@pytest.fixture(scope="module")
def mods():
    """Import the reproduction modules the way run.py does (its folder is on sys.path)."""
    saved = list(sys.path)
    sys.path[:0] = [str(_REPRO)]
    try:
        yield {name: importlib.import_module(name) for name in _MODULES}
    finally:
        sys.path[:] = saved
        for name in list(sys.modules):
            if name.split(".")[0] in _MODULES:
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


def test_registry_is_exactly_the_reported_experiments(experiments):
    assert experiments.ids() == _EXPECTED_IDS
    assert not any("cebra" in i for i in experiments.ids())


def test_offset10_experiments_mirror_their_acorn_twins(experiments):
    offset10 = [i for i in experiments.ids() if i.endswith("-offset10")]
    assert len(offset10) == 8
    assert not any(i.startswith(("perich", "language-acorn-multi")) for i in offset10)
    assert not any("multi" in i or "rn" in i.split("-") or "selfsup" in i for i in offset10)
    for i in offset10:
        r = experiments.get(i)
        twin = experiments.get(i.removesuffix("-offset10"))
        assert (r.family, r.datasets, r.default_seed) == (
            twin.family,
            twin.datasets,
            twin.default_seed,
        )
        cfg = r.build_for(r.default_seed).model_dump()
        twin_cfg = twin.build_for(twin.default_seed).model_dump()
        assert cfg["recipe"] == ("offset10_ctc" if r.kind == "sequence" else "offset10_gru")
        assert twin_cfg["recipe"] == ("offset36_ctc" if r.kind == "sequence" else "offset36_gru")
        assert {**cfg, "recipe": None} == {**twin_cfg, "recipe": None}
        assert cfg["offset"] == 4
        if "time_offset" in cfg:
            assert cfg["time_offset"] == 4


def test_default_seed_used_by_get(experiments):
    r = experiments.get("macaque-iwj-acorn")
    assert r.default_seed == 42 and r.build(r.default_seed).seed == 42


def test_language_knobs(experiments):
    for r in _all(experiments):
        if r.family != "language":
            continue
        cfg = r.build(0)
        assert cfg.n_batch == experiments.PAPER_LANGUAGE_STEPS, r.id
        if r.id.endswith("acorn-rn"):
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
        if r.id.endswith("acorn-rn"):
            assert cfg.random_l2_noise is True and cfg.adv.enabled is False, r.id
        else:
            assert cfg.random_l2_noise is False and cfg.adv.enabled is True, r.id


def test_perich_paper_steps(experiments):
    expected = {
        "perich-acorn": experiments.PERICH_ACORN_STEPS,
        "perich-acorn-selfsup": experiments.PERICH_ACORN_STEPS,
        "perich-acorn-multi": experiments.PAPER_PERICH_MULTI_STEPS,
        "perich-acorn-multi-selfsup": experiments.PAPER_PERICH_MULTI_STEPS,
    }
    for rid, steps in expected.items():
        cfg = experiments.get(rid).build(0)
        assert cfg.n_batch == steps, rid
        assert cfg.n_decoder_batches == experiments.PERICH_DECODER_STEPS, rid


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
    sys.path[:0] = [str(_REPRO)]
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


def test_list_sessions_prints_exactly_the_perich_keys(run, experiments, capsys):
    run.main(["list", "--sessions"])
    out = capsys.readouterr().out
    assert out.splitlines() == experiments.PERICH_KEYS
    assert len(experiments.PERICH_KEYS) == 111


def test_session_cli_errors_exit_2(run, experiments, capsys):
    key = experiments.PERICH_KEYS[5]
    for argv, text in (
        (["run", "perich-acorn", "--session", "nope", "--dry-run"], "list --sessions"),
        (["run", "macaque-com-acorn", "--session", key, "--dry-run"], "perich-acorn-selfsup"),
        (["list", "--sessions", "--family", "perich"], "--family"),
    ):
        with pytest.raises(SystemExit) as e:
            run.main(argv)
        assert e.value.code == 2
        assert text in capsys.readouterr().err


@pytest.mark.parametrize("rid", ["perich-acorn", "perich-acorn-selfsup"])
def test_session_builds_the_default_config_on_another_session(
    rid, run, experiments, monkeypatch, capsys
):
    _forbid_training(monkeypatch)
    key = experiments.PERICH_KEYS[5]
    assert key != "perich_co_c_1"
    run.main(["run", rid, "--session", key, "--dry-run"])
    assert f"data     {key}" in capsys.readouterr().out
    exp = experiments.get(rid)
    cfg, default = exp.build_for(0, key), exp.build(0)
    assert cfg.dataset_keys == [key] and default.dataset_keys == ["perich_co_c_1"]
    assert cfg.model_dump() | {"dataset_keys": None} == default.model_dump() | {
        "dataset_keys": None
    }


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
    monkeypatch.setattr(run, "maybe_save", lambda res, d: saved.update(res=res, dir=d))
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    run.main(["run", "perich-acorn", "--output-dir", str(out_dir), "--steps-scale", "0.01"])
    info = json.loads((out_dir / run.experiments.EXPERIMENT_FILE).read_text())
    assert info == {"experiment": "perich-acorn", "seed": 0, "steps_scale": 0.01}
    assert saved == {"res": "result", "dir": str(out_dir)}
    assert seen["cfg"].n_batch == 25


def test_run_records_the_session(run, monkeypatch, tmp_path):
    monkeypatch.setattr(acorn, "train_model", lambda cfg: "result")
    monkeypatch.setattr(run, "maybe_save", lambda *a: None)
    key = run.experiments.PERICH_KEYS[5]
    run.main(
        ["run", "perich-acorn", "--session", key, "--steps-scale", "0.01"]
        + ["--output-dir", str(tmp_path)]
    )
    info = json.loads((tmp_path / run.experiments.EXPERIMENT_FILE).read_text())
    assert info["session"] == key


def test_run_without_output_dir_writes_nothing(run, monkeypatch, tmp_path):
    monkeypatch.setattr(acorn, "train_model", lambda cfg: "result")
    monkeypatch.setattr(run, "maybe_save", lambda *a: None)
    monkeypatch.chdir(tmp_path)
    run.main(["run", "nlp10-acorn", "--steps-scale", "0.001"])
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
    monkeypatch.setattr(run, "maybe_save", lambda *a: None)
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


def test_read_config_rebuilds_the_recorded_session(mods, tmp_path):
    ev, key = mods["evaluate"], mods["experiments"].PERICH_KEYS[5]
    info = {"experiment": "perich-acorn", "seed": 3, "steps_scale": 1.0}
    (tmp_path / "experiment.json").write_text(json.dumps(info))
    assert ev.read_config(tmp_path).dataset_keys == ["perich_co_c_1"]
    (tmp_path / "experiment.json").write_text(json.dumps({**info, "session": key}))
    cfg = ev.read_config(tmp_path)
    assert cfg.dataset_keys == [key] and cfg.seed == 3


def test_eval_dispatch_from_run(run, capsys):
    with pytest.raises(SystemExit) as e:
        run.main(["eval", "--help"])
    assert e.value.code == 0
    assert "--sigma" in capsys.readouterr().out


def test_lm_dispatch_from_run(run, capsys):
    with pytest.raises(SystemExit) as e:
        run.main(["lm", "--help"])
    assert e.value.code == 0
    assert "--session-key" in capsys.readouterr().out


def test_perich_acorn_regularises_with_clb_on_every_session(experiments):
    exp = experiments.get("perich-acorn")
    assert exp.build(0).clb is True
    other = experiments.PERICH_KEYS[5]
    assert other != "perich_co_c_1"
    assert exp.build_for(0, other).clb is True


def test_time_positive_and_cache_settings_of_the_perich_experiments(experiments):
    ssl = {"perich-acorn-selfsup", "perich-acorn-multi-selfsup"}
    multi = {"perich-acorn-multi", "perich-acorn-multi-selfsup"}
    for r in _all(experiments):
        if r.family not in ("macaque", "perich"):
            continue
        cfg = r.build(0)
        assert cfg.time_positive == ("both" if r.id in ssl else "forward"), r.id
        if r.id in multi:
            assert cfg.adv.cache_pos_neg is False, r.id
