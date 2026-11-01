"""Re-score a saved time-bin run under clean input, Gaussian noise and a PGD attack.

No training: the encoder and decoders are read from a run directory written by
``run.py run --output-dir`` (it records the experiment next to the weights; ``--config-json``
supplies a ``TrainConfig`` instead). Every session of the run is scored on its test set
(the seen day for macaque datasets). Defaults: Gaussian sigma 0.75 (mean of 20 draws),
10-step l2 PGD with eps 0.5. The scores are printed and written to ``robustness.json`` in
the run directory.

    python examples/reproduction/evaluate.py runs/perich-acorn [--conditions clean pgd]
        [--sigma 0.75] [--eps 0.5 | --attack-eps-grid 0.1 0.25 0.5] [--sessions KEY ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import experiments

from acorn import TrainResult
from acorn.eval.noise import score_under_gaussian_noise

RESULT_FILE = "robustness.json"
CONDITIONS = ("clean", "noise", "pgd")
NOISE_REPEATS = 20
NOISE_SEED_SCHEDULES = ("perich_single", "perich_multi", "hippo_single", "hippo_multi")


def gaussian_noise_seeds(std: float, n_repeats: int, schedule: str) -> list[int]:
    """Return the per-draw seed sequence of a noise evaluation.

    ``perich_single`` uses ``i * int(std*10 + .1)``; ``perich_multi`` and ``hippo_multi`` use
    ``i + int(std*10 + .1)``; ``hippo_single`` uses the offset ``int(std*10 + .55)``.
    """
    if schedule not in NOISE_SEED_SCHEDULES:
        raise ValueError(f"schedule must be one of: {', '.join(NOISE_SEED_SCHEDULES)}")
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
    if schedule == "perich_single":
        return [i * int(std * 10 + 0.1) for i in range(n_repeats)]
    offset = int(std * 10 + (0.55 if schedule == "hippo_single" else 0.1))
    return [i + offset for i in range(n_repeats)]


def score_result_noise(
    result: TrainResult,
    x_by_key: dict,
    y_by_key: dict,
    stds,
    *,
    n_repeats: int = 1,
    seed_schedule: str = "perich_single",
) -> dict:
    """Score each session under iid Gaussian noise (``seed_schedule``: see ``gaussian_noise_seeds``)."""
    decoder0 = next(iter(result.decoders.values()))
    device = next(decoder0.parameters()).device
    out = {}
    for key, decoder in result.decoders.items():
        out[key] = {}
        for std in stds:
            scores = [
                score_under_gaussian_noise(
                    result.model,
                    decoder,
                    x_by_key[key],
                    y_by_key[key],
                    std,
                    session_key=key,
                    device=device,
                    seed=seed,
                )
                for seed in gaussian_noise_seeds(std, n_repeats, seed_schedule)
            ]
            out[key][std] = float(sum(scores) / len(scores))
    return out


def read_config(run_dir: Path, config_json: Path | None = None):
    """The run's ``TrainConfig``: from ``config_json``, else rebuilt from ``experiment.json``."""
    from acorn import TrainConfig

    if config_json is not None:
        cfg = TrainConfig.model_validate(json.loads(Path(config_json).read_text()))
    else:
        info = json.loads((run_dir / experiments.EXPERIMENT_FILE).read_text())
        cfg = experiments.get(info["experiment"]).build_for(info["seed"], info.get("session"))
    if not isinstance(cfg, TrainConfig):
        raise SystemExit(
            "evaluate.py scores time-bin runs; language runs report CER (PER for speech) at the end of training."
        )
    return cfg


def noise_schedule(cfg) -> str:
    """Seed schedule of the noise draws: the single- or multi-session script of the dataset."""
    from acorn.data.registry import DATASET_REGISTRY

    group = DATASET_REGISTRY[cfg.dataset_keys[0]].dataset_group
    family = "hippo" if group == "hippo" else "perich"  # motor runs follow the Perich scripts
    return f"{family}_{'multi' if len(cfg.dataset_keys) > 1 else 'single'}"


def evaluate_run(
    run_dir,
    *,
    conditions=CONDITIONS,
    sigma: float = 0.75,
    eps: float = 0.5,
    steps: int = 10,
    eps_grid=None,
    noise_repeats: int = NOISE_REPEATS,
    sessions=None,
    config=None,
    device: str = "cpu",
) -> dict:
    """Score a saved run on the test set of each session; returns the scores as a dict.

    ``eps_grid`` replaces ``eps`` with a sweep of PGD budgets. The result is
    ``{"sessions": {key: {"test_set", "clean", "noise": {sigma: r2}, "pgd": {eps: r2}}}, ...}``,
    holding only the requested conditions.
    """
    import torch

    from acorn import load_run
    from acorn.data.registry import DATASET_REGISTRY
    from acorn.eval import l2_attack_eval, load_eval_data

    run_dir = Path(run_dir)
    conditions = tuple(conditions)
    if not conditions or set(conditions) - set(CONDITIONS):
        raise ValueError(f"conditions must be a non-empty subset of {CONDITIONS}")
    cfg = config if config is not None else read_config(run_dir)
    result = load_run(run_dir, config=cfg, map_location=device)
    keys = list(sessions or cfg.dataset_keys)
    if not set(keys) <= set(cfg.dataset_keys):
        raise ValueError(f"sessions must be among the run's: {list(cfg.dataset_keys)}")
    budgets = [float(e) for e in (eps_grid if eps_grid is not None else [eps])]

    data = {key: load_eval_data(key, clb=cfg.clb) for key in keys}
    x_by_key = {key: x for key, (x, _) in data.items()}
    y_by_key = {key: y for key, (_, y) in data.items()}
    scores: dict[str, dict] = {}
    for key in keys:
        macaque = DATASET_REGISTRY[key].dataset_group == "macaque"
        scores[key] = {"test_set": "seen test set" if macaque else "test set"}
    noise = None
    if "noise" in conditions:
        one = type(result)(
            model=result.model, decoders={k: result.decoders[k] for k in keys}, metrics={}
        )
        noise = score_result_noise(
            one,
            x_by_key,
            y_by_key,
            [sigma],
            n_repeats=noise_repeats,
            seed_schedule=noise_schedule(cfg),
        )
    for key in keys:
        model, decoder = result.model, result.decoders[key]
        device_ = next(decoder.parameters()).device
        x, y = x_by_key[key].to(device_), y_by_key[key].to(device_)
        if "clean" in conditions:
            with torch.no_grad():
                scores[key]["clean"] = float(decoder.score(model.transform(x, key), y, device_))
        if noise is not None:
            scores[key]["noise"] = {str(sigma): noise[key][sigma]}
        if "pgd" in conditions:
            scores[key]["pgd"] = {}
            for budget in budgets:
                x_adv = l2_attack_eval(
                    x, y, model, decoder, key, epsilon=budget, num_steps=steps, device=device_
                )
                with torch.no_grad():
                    emb = model.transform(x_adv, key)
                    scores[key]["pgd"][str(budget)] = float(decoder.score(emb, y, device_))
    return {
        "run": str(run_dir),
        "recipe": cfg.recipe,
        "seed": cfg.seed,
        "conditions": list(conditions),
        "sigma": sigma,
        "noise_repeats": noise_repeats if noise is not None else None,
        "steps": steps,
        "sessions": scores,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--sigma", type=float, default=0.75, help="Gaussian noise std")
    parser.add_argument("--noise-repeats", type=int, default=NOISE_REPEATS)
    parser.add_argument("--eps", type=float, default=0.5, help="PGD l2 budget")
    parser.add_argument("--attack-eps-grid", nargs="+", type=float, help="sweep of PGD budgets")
    parser.add_argument("--steps", type=int, default=10, help="PGD steps")
    parser.add_argument("--sessions", nargs="+", help="dataset keys (default: all of the run)")
    parser.add_argument(
        "--config-json", type=Path, help="TrainConfig json (default: experiment.json)"
    )
    parser.add_argument("--device", default="auto", help="cpu, cuda or auto")
    parser.add_argument(
        "--output", type=Path, help=f"results json (default: <run_dir>/{RESULT_FILE})"
    )
    args = parser.parse_args(argv)

    from acorn.utils.device import resolve_device

    report = evaluate_run(
        args.run_dir,
        conditions=args.conditions,
        sigma=args.sigma,
        eps=args.eps,
        steps=args.steps,
        eps_grid=args.attack_eps_grid,
        noise_repeats=args.noise_repeats,
        sessions=args.sessions,
        config=read_config(args.run_dir, args.config_json) if args.config_json else None,
        device=str(resolve_device(args.device)),
    )
    for key, row in report["sessions"].items():
        print(f"{key} ({row['test_set']}):", {k: v for k, v in row.items() if k != "test_set"})
    (args.output or args.run_dir / RESULT_FILE).write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
