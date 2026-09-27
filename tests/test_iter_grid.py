"""Off-main iter_grid jobs must not rewrite main example hypers."""

from __future__ import annotations

import ast
from pathlib import Path

from examples.iter_grid.run import build_jobs

_EX = Path(__file__).resolve().parents[1] / "examples"


def _assign_map(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in {
            "TrainConfig",
            "AdvConfig",
        }:
            for kw in node.keywords:
                if isinstance(kw.value, ast.Constant):
                    out[kw.arg] = kw.value.value
    return out


def test_main_acorn_singles_still_sklearn_cebra():
    for name in (
        "perich_cebra_adv.py",
        "perich_cebra_adv_nozscore.py",
        "perich_cebra_time_adv.py",
        "hippo_cebra_adv.py",
        "hippo_cebra_adv_nozscore.py",
        "hippo_cebra_adv_time.py",
    ):
        got = _assign_map(_EX / name)
        assert got["recipe"] == "offset36_cebra", name
        assert got["n_batch"] == 2500, name


def test_main_perich_multi_still_40k():
    for name in (
        "perich_multi.py",
        "perich_multi_nozscore.py",
        "perich_multi_time.py",
        "perich_multi_oneshot.py",
    ):
        got = _assign_map(_EX / name)
        assert got["recipe"] == "offset36_gru", name
        assert got["n_batch"] == 40000, name
        assert "decoder_keep_best" not in got, name


def test_iter_grid_jobs_cover_budget_and_keep_best():
    jobs = build_jobs(42)
    assert "ig-pm10z-fix" in jobs
    assert "ig-pm10nz-kb" in jobs
    assert "ig-pm20z-fix" in jobs
    assert "ig-pm40z-kb" in jobs
    assert "ig-pm40z-fix" not in jobs
    assert "ig-n1-2500-nz-fix" in jobs
    assert jobs["ig-pm10z-fix"].n_batch == 10000
    assert jobs["ig-pm10z-fix"].zscore is True
    assert jobs["ig-pm10z-fix"].decoder_keep_best is False
    assert jobs["ig-pm10nz-kb"].zscore is False
    assert jobs["ig-pm10nz-kb"].decoder_keep_best is True
    assert jobs["ig-n1-2500-nz-fix"].n_batch == 2500
    assert jobs["ig-n1-2500-nz-fix"].dataset_keys == ["perich_c_co_1"]
    assert jobs["ig-h-multi-kb"].decoder_keep_best is True
    assert jobs["ig-h-multi-kb"].zscore is False
    assert jobs["ig-mac-jango-kb"].recipe == "offset36_gru_advdec"
    assert jobs["ig-dtb-kb"].decoder_keep_best is True
    assert all(cfg.seed == 42 for cfg in jobs.values())
