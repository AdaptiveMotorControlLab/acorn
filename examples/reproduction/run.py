"""Run the paper experiments: list, run, eval.

    python examples/reproduction/run.py list [--family language|motor|perich]
    python examples/reproduction/run.py run nlp21-acorn --output-dir runs/nlp21 --seed 0
    python examples/reproduction/run.py run macaque-iwj-acorn --dry-run
    python examples/reproduction/run.py eval runs/iwj --sigma 0.75 --eps 0.5

``run`` trains one experiment (see ``list``) at its full training schedule and, with
``--output-dir``, saves the run. Repeat ``run`` with several ``--seed`` values to average over
seeds. ``--steps-scale 0.01`` gives a short smoke run. ``--evaluate`` re-scores the saved
time-bin run after training; ``eval`` does the same for an existing run, under Gaussian noise
and a PGD attack, without training (see ``evaluate.py``).
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import experiments

WIDTH = 100
ID_COL = 32


def _list(args) -> None:
    for family, items in experiments.by_family().items():
        if args.family and family != args.family:
            continue
        print(f"\n{experiments.FAMILIES[family]}")
        for r in items:
            summary = (
                f"{r.summary} (ablation)" if r.paper_items == experiments.ABLATION else r.summary
            )
            rows = textwrap.wrap(summary, WIDTH - ID_COL - 4) or [""]
            print(f"  {r.id:<{ID_COL}}  {rows[0]}")
            for row in rows[1:]:
                print(f"  {'':<{ID_COL}}  {row}")
    print()


def _steps(cfg) -> str:
    parts = [f"{cfg.n_batch:,} encoder steps"]
    if hasattr(cfg, "n_decoder_batches"):
        parts.append(f"{cfg.n_decoder_batches:,} decoder steps")
    return ", ".join(parts)


def _run(args) -> None:
    experiment = experiments.get(args.experiment)
    seed = experiment.default_seed if args.seed is None else args.seed
    cfg = experiments.scale_steps(experiment.build(seed), args.steps_scale)
    data = (
        ", ".join(experiment.datasets)
        if len(experiment.datasets) < 5
        else f"{len(experiment.datasets)} datasets"
    )
    print(f"\n{experiment.id} \u2014 {experiment.title}")
    print(f"  paper    {experiment.paper_items}")
    print(f"  data     {data}")
    print(f"  seed     {seed}")
    scale = "" if args.steps_scale == 1.0 else f"  (full steps x {args.steps_scale:g})"
    print(f"  steps    {_steps(cfg)}{scale}\n")
    if args.evaluate and experiment.kind == "sequence":
        raise SystemExit(
            "--evaluate scores time-bin runs. Language runs report CER (PER for speech) "
            "at the end of training."
        )
    if args.evaluate and not args.output_dir:
        raise SystemExit("--evaluate needs --output-dir (the saved run is what gets scored).")
    if args.dry_run:
        print(cfg.model_dump_json(indent=2))
        return
    from _common import maybe_save

    from acorn import train_model

    result = train_model(cfg)
    maybe_save(result, args.output_dir)
    if args.output_dir:
        payload = {"experiment": experiment.id, "seed": seed, "steps_scale": args.steps_scale}
        (Path(args.output_dir) / experiments.EXPERIMENT_FILE).write_text(
            json.dumps(payload, indent=2)
        )
        print(f"Saved run to {args.output_dir}")
        if args.evaluate:
            _eval([str(args.output_dir)])


def _eval(argv: list[str]) -> None:
    import evaluate

    evaluate.main(argv)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "eval":  # evaluate.py owns its own options
        return _eval(argv[1:])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list", help="show the experiment catalog")
    p.add_argument("--family", choices=experiments.FAMILIES)
    p = sub.add_parser("run", help="train one experiment")
    p.add_argument("experiment", help="experiment id, e.g. nlp21-acorn (see `list`)")
    p.add_argument(
        "--seed", type=int, default=None, help="training seed (default: the experiment's)"
    )
    p.add_argument("--output-dir", default=None, help="save the run (checkpoint, metrics) here")
    p.add_argument(
        "--steps-scale", type=float, default=1.0, help="multiply step counts (default 1)"
    )
    p.add_argument(
        "--evaluate",
        action="store_true",
        help="after training, re-score the saved run (time-bin experiments; needs --output-dir)",
    )
    p.add_argument("--dry-run", action="store_true", help="print the resolved config and exit")
    sub.add_parser("eval", help="re-score a saved run (options: eval --help)")
    args = parser.parse_args(argv)
    {"list": _list, "run": _run}[args.command](args)


if __name__ == "__main__":
    main()
