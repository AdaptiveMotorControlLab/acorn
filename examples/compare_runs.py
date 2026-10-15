"""Compare two saved runs of the same experiment and write a CSV table.

Typical use: run an ACORN-Multi-settings script on one dataset (perich_acorn_matched.py) and
the matching single-dataset script (perich_acorn.py) with --output-dir, then

    python examples/compare_runs.py runs/perich_acorn_matched runs/perich_acorn

The table lists the seen-day test R2 (and the noise and PGD scores when present) of both runs
next to their settings, and is written to ``compare_runs.csv`` beside the first run.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from acorn.utils.legacy import normalize_metrics

_ONE_DATASET = (
    "ACORN-Multi settings on one dataset vs the single-dataset script (recipe offset36_cebra); "
    "n_batch; seed; zscore"
)
_MULTI_ZSCORE = "z-score variant vs the multi-dataset script; seed"


def _pair(kind: str, new_script: str, original_script: str, confounds: str) -> dict[str, str]:
    return {
        "kind": kind,
        "new_script": new_script,
        "original_script": original_script,
        "confounds": confounds,
    }


PAIRING = {
    "perich_acorn_matched.py": _pair(
        "one_dataset", "perich_acorn_matched.py", "perich_acorn.py", _ONE_DATASET
    ),
    "perich_acorn_matched_no_zscore.py": _pair(
        "one_dataset", "perich_acorn_matched_no_zscore.py", "perich_acorn.py", _ONE_DATASET
    ),
    "perich_acorn_matched_rt_m_no_zscore.py": _pair(
        "one_dataset",
        "perich_acorn_matched_rt_m_no_zscore.py",
        "demo_perich_single.ipynb",
        _ONE_DATASET,
    ),
    "perich_acorn_matched_rt_m.py": _pair(
        "one_dataset", "perich_acorn_matched_rt_m.py", "demo_perich_single.ipynb", _ONE_DATASET
    ),
    "hippocampus_acorn_matched.py": _pair(
        "one_dataset", "hippocampus_acorn_matched.py", "hippocampus_acorn.py", _ONE_DATASET
    ),
    "hippocampus_acorn_matched_zscore.py": _pair(
        "one_dataset", "hippocampus_acorn_matched_zscore.py", "hippocampus_acorn.py", _ONE_DATASET
    ),
    "hippocampus_acorn_multi_zscore.py": _pair(
        "multi_zscore",
        "hippocampus_acorn_multi_zscore.py",
        "hippocampus_acorn_multi.py",
        _MULTI_ZSCORE,
    ),
    "perich_acorn_multi_no_zscore.py": _pair(
        "multi_zscore",
        "perich_acorn_multi_no_zscore.py",
        "perich_acorn_multi.py",
        _MULTI_ZSCORE,
    ),
}

COLUMNS = [
    "kind",
    "new_script",
    "original_script",
    "key",
    "seed",
    "r2_seen_test_new",
    "r2_seen_test_original",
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
    return normalize_metrics(json.loads(path.read_text(encoding="utf-8")))


def _metrics_file(path: Path) -> Path | None:
    if path.is_file() and path.name == "metrics.json":
        return path
    candidate = path / "metrics.json"
    if candidate.is_file():
        return candidate
    return None


def _seen_test(metrics: dict[str, Any]) -> dict[str, float]:
    nested = metrics.get("per_dataset")
    if isinstance(nested, dict):
        out: dict[str, float] = {}
        for key, row in nested.items():
            if isinstance(row, dict) and "r2_seen_test" in row:
                out[str(key)] = float(row["r2_seen_test"])
        return out
    if "r2_seen_test" in metrics:
        keys = metrics.get("datasets") or ["_"]
        return {str(keys[0]): float(metrics["r2_seen_test"])}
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
            "kind": "one_dataset",
            "new_script": name,
            "original_script": name,
            "confounds": _ONE_DATASET,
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
    new_seen_test = _seen_test(new_metrics)
    original_seen_test = _seen_test(original_metrics)
    new_noise = _demo_cond(new_metrics, "noise")
    original_noise = _demo_cond(original_metrics, "noise")
    new_adv = _demo_cond(new_metrics, "adv")
    original_adv = _demo_cond(original_metrics, "adv")
    keys = sorted(set(new_seen_test) | set(original_seen_test)) or ["_"]
    rows: list[dict[str, Any]] = []
    for key in keys:
        rows.append(
            {
                "kind": pair["kind"],
                "new_script": pair["new_script"],
                "original_script": pair["original_script"],
                "key": key,
                "seed": new_metrics.get("seed", original_metrics.get("seed")),
                "r2_seen_test_new": new_seen_test.get(key),
                "r2_seen_test_original": original_seen_test.get(key),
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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("new", help="run directory (or metrics.json) of the new script")
    parser.add_argument("original", help="run directory (or metrics.json) of the original script")
    args = parser.parse_args(argv)
    new_path = Path(args.new)
    rows = compare(new_path, args.original)
    write_table(rows, new_path.parent / "compare_runs.csv")


if __name__ == "__main__":
    main()
