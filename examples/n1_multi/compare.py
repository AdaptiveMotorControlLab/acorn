from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

_N1_VS_ACORN = "N=1 offset36_gru vs original Acorn offset36_cebra+adv; n_batch; seed; zscore"
_MULTI_ZSCORE = "new multi z-score vs original Acorn multi; seed"

PAIRING = {
    "perich_n1.py": {
        "kind": "n1_single",
        "new_script": "perich_n1.py",
        "original_script": "perich_cebra_adv.py",
        "confounds": _N1_VS_ACORN,
    },
    "perich_n1_nozscore.py": {
        "kind": "n1_single",
        "new_script": "perich_n1_nozscore.py",
        "original_script": "perich_cebra_adv.py",
        "confounds": _N1_VS_ACORN,
    },
    "demo_perich_single.py": {
        "kind": "n1_single",
        "new_script": "demo_perich_single.py",
        "original_script": "demo_perich_single.ipynb",
        "confounds": _N1_VS_ACORN,
    },
    "demo_perich_single_zscore.py": {
        "kind": "n1_single",
        "new_script": "demo_perich_single_zscore.py",
        "original_script": "demo_perich_single.ipynb",
        "confounds": _N1_VS_ACORN,
    },
    "hippo_n1.py": {
        "kind": "n1_single",
        "new_script": "hippo_n1.py",
        "original_script": "hippo_cebra_adv.py",
        "confounds": _N1_VS_ACORN,
    },
    "hippo_n1_zscore.py": {
        "kind": "n1_single",
        "new_script": "hippo_n1_zscore.py",
        "original_script": "hippo_cebra_adv.py",
        "confounds": _N1_VS_ACORN,
    },
    "hippo_multi_zscore.py": {
        "kind": "multi_zscore",
        "new_script": "hippo_multi_zscore.py",
        "original_script": "hippo_multi.py",
        "confounds": _MULTI_ZSCORE,
    },
    "perich_multi_nozscore.py": {
        "kind": "multi_zscore",
        "new_script": "perich_multi_nozscore.py",
        "original_script": "perich_multi.py",
        "confounds": _MULTI_ZSCORE,
    },
}

COLUMNS = [
    "kind",
    "new_script",
    "original_script",
    "key",
    "seed",
    "r2_holdout_new",
    "r2_holdout_original",
    "r2_noise_new",
    "r2_noise_original",
    "r2_adv_new",
    "r2_adv_original",
    "recipe_new",
    "recipe_original",
    "n_batch_new",
    "n_batch_original",
    "enc_lr_new",
    "enc_lr_original",
    "zscore_new",
    "zscore_original",
    "adv_new",
    "adv_original",
    "confounds",
]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics_file(path: Path) -> Path | None:
    if path.is_file() and path.name == "metrics.json":
        return path
    candidate = path / "metrics.json"
    if candidate.is_file():
        return candidate
    return None


def _holdout(metrics: dict[str, Any]) -> dict[str, float]:
    nested = metrics.get("per_dataset")
    if isinstance(nested, dict):
        out: dict[str, float] = {}
        for key, row in nested.items():
            if isinstance(row, dict) and "r2_holdout" in row:
                out[str(key)] = float(row["r2_holdout"])
        return out
    if "r2_holdout" in metrics:
        keys = metrics.get("datasets") or ["_"]
        return {str(keys[0]): float(metrics["r2_holdout"])}
    return {}


def _demo_cond(metrics: dict[str, Any], cond: str) -> dict[str, float]:
    demo = metrics.get("demo_eval")
    if not isinstance(demo, dict):
        return {}
    by_key = demo.get(cond)
    if not isinstance(by_key, dict):
        return {}
    return {str(k): float(v) for k, v in by_key.items()}


def _load_side(path: Path) -> tuple[dict[str, dict[str, Any]], str]:
    metrics_path = _metrics_file(path)
    if metrics_path is not None:
        metrics = _read_json(metrics_path)
        return {metrics_path.parent.name: metrics}, metrics_path.parent.name
    runs: dict[str, dict[str, Any]] = {}
    if path.is_dir():
        for child in sorted(path.iterdir()):
            mf = child / "metrics.json"
            if child.is_dir() and mf.is_file():
                runs[child.name] = _read_json(mf)
    return runs, path.name


def _pairing_for(name: str) -> dict[str, str]:
    key = name if name.endswith(".py") else f"{name}.py"
    return (
        PAIRING.get(key)
        or PAIRING.get(name)
        or {
            "kind": "n1_single",
            "new_script": name,
            "original_script": name,
            "confounds": _N1_VS_ACORN,
        }
    )


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def compare(new_path: str | Path, original_path: str | Path) -> list[dict[str, Any]]:
    new_p = Path(new_path)
    original_p = Path(original_path)
    new_runs, new_name = _load_side(new_p)
    original_runs, _ = _load_side(original_p)
    pair = _pairing_for(new_name)
    new_metrics = next(iter(new_runs.values()), {})
    original_metrics = next(iter(original_runs.values()), {})
    new_holdout = _holdout(new_metrics)
    original_holdout = _holdout(original_metrics)
    new_noise = _demo_cond(new_metrics, "noise")
    original_noise = _demo_cond(original_metrics, "noise")
    new_adv = _demo_cond(new_metrics, "adv")
    original_adv = _demo_cond(original_metrics, "adv")
    keys = sorted(set(new_holdout) | set(original_holdout)) or ["_"]
    rows: list[dict[str, Any]] = []
    for key in keys:
        rows.append(
            {
                "kind": pair["kind"],
                "new_script": pair["new_script"],
                "original_script": pair["original_script"],
                "key": key,
                "seed": new_metrics.get("seed", original_metrics.get("seed")),
                "r2_holdout_new": new_holdout.get(key),
                "r2_holdout_original": original_holdout.get(key),
                "r2_noise_new": new_noise.get(key),
                "r2_noise_original": original_noise.get(key),
                "r2_adv_new": new_adv.get(key),
                "r2_adv_original": original_adv.get(key),
                "recipe_new": new_metrics.get("recipe"),
                "recipe_original": original_metrics.get("recipe"),
                "n_batch_new": new_metrics.get("nBatch"),
                "n_batch_original": original_metrics.get("nBatch"),
                "enc_lr_new": new_metrics.get("enc_lr"),
                "enc_lr_original": original_metrics.get("enc_lr"),
                "zscore_new": new_metrics.get("zscore"),
                "zscore_original": original_metrics.get("zscore"),
                "adv_new": new_metrics.get("adv"),
                "adv_original": original_metrics.get("adv"),
                "confounds": pair["confounds"],
            }
        )
    return rows


def write_table(rows: list[dict[str, Any]], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: _cell(row.get(col)) for col in COLUMNS})
    print(dest.read_text(encoding="utf-8"), end="")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("new")
    parser.add_argument("original")
    args = parser.parse_args(argv)
    new_path = Path(args.new)
    rows = compare(new_path, args.original)
    write_table(rows, new_path.parent / "n1_compare.csv")


if __name__ == "__main__":
    main()
