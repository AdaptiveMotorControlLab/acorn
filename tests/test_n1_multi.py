from __future__ import annotations

import ast
import json
from pathlib import Path

from examples import _common
from examples.n1_multi.compare import compare

_REPO = Path(__file__).resolve().parents[1]
_EX = _REPO / "examples"

PAIRS = [
    ("n1_multi/perich_n1.py", "perich_multi.py", ["perich_c_co_1"]),
    ("n1_multi/perich_n1_nozscore.py", "perich_multi_nozscore.py", ["perich_c_co_1"]),
    ("n1_multi/demo_perich_single.py", "perich_multi_nozscore.py", ["perich_m_rt_3"]),
    ("n1_multi/demo_perich_single_zscore.py", "perich_multi.py", ["perich_m_rt_3"]),
    ("n1_multi/hippo_n1.py", "hippo_multi.py", ["hippo_achilles"]),
    ("n1_multi/hippo_n1_zscore.py", "hippo_multi_zscore.py", ["hippo_achilles"]),
]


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
                elif isinstance(kw.value, ast.List):
                    out[kw.arg] = [
                        elt.id if isinstance(elt, ast.Name) else getattr(elt, "value", None)
                        for elt in kw.value.elts
                    ]
                elif (
                    kw.arg is None
                    and isinstance(kw.value, ast.Name)
                    and isinstance(getattr(_common, kw.value.id, None), dict)
                ):
                    out.update(getattr(_common, kw.value.id))
    return out


def test_n1_counterparts_match_templates_except_dataset_keys():
    for rel, template, keys in PAIRS:
        got = _assign_map(_EX / rel)
        expect = _assign_map(_EX / template)
        assert got["dataset_keys"] == keys, rel
        assert len(got["dataset_keys"]) == 1, rel
        leftover = {k: v for k, v in got.items() if k not in {"dataset_keys", "n_batch"}}
        template_vals = {k: v for k, v in expect.items() if k not in {"dataset_keys", "n_batch"}}
        assert leftover == template_vals, (rel, leftover, template_vals)
        if "hippo" in rel:
            assert got["n_batch"] == 20000, rel
        elif "nozscore" in rel or "demo_perich_single.py" in rel:
            assert got["n_batch"] == 10000, rel
        else:
            assert got["n_batch"] == 2500, rel


def test_hippo_multi_zscore_matches_hippo_multi_except_zscore():
    got = _assign_map(_EX / "hippo_multi_zscore.py")
    expect = _assign_map(_EX / "hippo_multi.py")
    assert got["zscore"] is True
    assert "zscore" not in expect
    leftover = {k: v for k, v in got.items() if k not in {"dataset_keys", "zscore"}}
    template_vals = {k: v for k, v in expect.items() if k not in {"dataset_keys", "zscore"}}
    assert leftover == template_vals


def test_n1_counterparts_cover_pm_zscore_and_keys():
    names = {rel.split("/", 1)[1] for rel, _, _ in PAIRS}
    assert names == {
        "perich_n1.py",
        "perich_n1_nozscore.py",
        "demo_perich_single.py",
        "demo_perich_single_zscore.py",
        "hippo_n1.py",
        "hippo_n1_zscore.py",
    }
    templates = {template for _, template, _ in PAIRS}
    assert templates == {
        "perich_multi.py",
        "perich_multi_nozscore.py",
        "hippo_multi.py",
        "hippo_multi_zscore.py",
    }


def test_compare_n1_vs_original_acorn(tmp_path):
    n1 = tmp_path / "perich_n1.py"
    acorn = tmp_path / "perich_cebra_adv"
    n1.mkdir()
    acorn.mkdir()
    (n1 / "metrics.json").write_text(
        json.dumps(
            {
                "recipe": "offset36_gru",
                "seed": 42,
                "nBatch": 40000,
                "enc_lr": 1e-4,
                "zscore": True,
                "adv": True,
                "datasets": ["perich_c_co_1"],
                "per_dataset": {"perich_c_co_1": {"r2_holdout": 0.5}},
            }
        ),
        encoding="utf-8",
    )
    (acorn / "metrics.json").write_text(
        json.dumps(
            {
                "recipe": "offset36_cebra",
                "seed": 42,
                "nBatch": 2500,
                "enc_lr": 3e-4,
                "zscore": False,
                "adv": True,
                "datasets": ["perich_c_co_1"],
                "per_dataset": {"perich_c_co_1": {"r2_holdout": 0.4}},
            }
        ),
        encoding="utf-8",
    )
    rows = compare(n1, acorn)
    assert len(rows) == 1
    assert rows[0]["key"] == "perich_c_co_1"
    assert rows[0]["r2_holdout_new"] == 0.5
    assert rows[0]["r2_holdout_original"] == 0.4
    assert rows[0]["kind"] == "n1_single"
    assert rows[0]["original_script"] == "perich_cebra_adv.py"


def test_compare_new_multi_zscore_vs_original_multi(tmp_path):
    new = tmp_path / "hippo_multi_zscore.py"
    original = tmp_path / "hippo_multi"
    new.mkdir()
    original.mkdir()
    (new / "metrics.json").write_text(
        json.dumps(
            {
                "recipe": "offset36_gru",
                "seed": 42,
                "nBatch": 20000,
                "zscore": True,
                "adv": True,
                "datasets": ["hippo_achilles"],
                "per_dataset": {"hippo_achilles": {"r2_holdout": 0.7}},
            }
        ),
        encoding="utf-8",
    )
    (original / "metrics.json").write_text(
        json.dumps(
            {
                "recipe": "offset36_gru",
                "seed": 42,
                "nBatch": 20000,
                "zscore": False,
                "adv": True,
                "datasets": ["hippo_achilles"],
                "per_dataset": {"hippo_achilles": {"r2_holdout": 0.6}},
            }
        ),
        encoding="utf-8",
    )
    rows = compare(new, original)
    assert len(rows) == 1
    assert rows[0]["kind"] == "multi_zscore"
    assert rows[0]["r2_holdout_new"] == 0.7
    assert rows[0]["r2_holdout_original"] == 0.6
    assert rows[0]["original_script"] == "hippo_multi.py"
