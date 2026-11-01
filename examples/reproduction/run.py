"""Run the paper experiments: list, run, eval, lm.

    python examples/reproduction/run.py list [--family language|motor|perich | --sessions]
    python examples/reproduction/run.py run nlp21-acorn --output-dir runs/nlp21 --seed 0
    python examples/reproduction/run.py run macaque-iwj-acorn --dry-run
    python examples/reproduction/run.py run perich-acorn --session perich_co_c_2 --dry-run
    python examples/reproduction/run.py eval runs/iwj --sigma 0.75 --eps 0.5
    python examples/reproduction/run.py lm runs/nlp21 --yes

``run`` trains one experiment (see ``list``) at its full training schedule and, with
``--output-dir``, saves the run. The single-session Perich experiments train on CO-C 1 unless
``--session KEY`` picks another session (``list --sessions`` prints the keys). Repeat ``run`` with several ``--seed`` values to average over
seeds. ``--steps-scale 0.01`` gives a short smoke run. ``--evaluate`` re-scores the saved
time-bin run after training; ``eval`` does the same for an existing run, under Gaussian noise
and a PGD attack, without training (see ``evaluate.py``). ``lm`` prints the pre-LM CER/PER of a
saved language run and rescores it with the language model (needs Docker; see ``lm.py``).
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
    if args.sessions:
        print("\n".join(experiments.PERICH_KEYS))
        return
    for family, items in experiments.by_family().items():
        if args.family and family != args.family:
            continue
        print(f"\n{experiments.FAMILIES[family]}")
        for r in items:
            rows = textwrap.wrap(r.summary, WIDTH - ID_COL - 4) or [""]
            print(f"  {r.id:<{ID_COL}}  {rows[0]}")
            for row in rows[1:]:
                print(f"  {'':<{ID_COL}}  {row}")
    print()


def _check_session(parser, args) -> None:
    taking = ", ".join(experiments.session_ids())
    if args.experiment in experiments.EXPERIMENTS and not experiments.get(args.experiment).sessions:
        parser.error(f"--session is not available for {args.experiment}; it applies to: {taking}")
    if args.session not in experiments.PERICH_KEYS:
        parser.error(
            f"unknown Perich session {args.session!r}; `run.py list --sessions` prints the keys"
        )


def _steps(cfg) -> str:
    parts = [f"{cfg.n_batch:,} encoder steps"]
    if hasattr(cfg, "n_decoder_batches"):
        parts.append(f"{cfg.n_decoder_batches:,} decoder steps")
    return ", ".join(parts)


def _run(args) -> None:
    experiment = experiments.get(args.experiment)
    seed = experiment.default_seed if args.seed is None else args.seed
    cfg = experiments.scale_steps(experiment.build_for(seed, args.session), args.steps_scale)
    keys = cfg.dataset_keys
    data = ", ".join(keys) if len(keys) < 5 else f"{len(keys)} datasets"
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
    from acorn import train_model

    result = train_model(cfg)
    maybe_save(result, args.output_dir)
    if args.output_dir:
        payload = {"experiment": experiment.id, "seed": seed, "steps_scale": args.steps_scale}
        if args.session:
            payload["session"] = args.session
        (Path(args.output_dir) / experiments.EXPERIMENT_FILE).write_text(
            json.dumps(payload, indent=2)
        )
        print(f"Saved run to {args.output_dir}")
        if args.evaluate:
            _eval([str(args.output_dir)])


def maybe_save(result, output_dir) -> None:
    if output_dir:
        from acorn.io import save_run

        save_run(result, output_dir)


def _eval(argv: list[str]) -> None:
    import evaluate

    evaluate.main(argv)


def _lm(argv: list[str]) -> None:
    import lm

    lm.main(argv)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "eval":  # evaluate.py owns its own options
        return _eval(argv[1:])
    if argv and argv[0] == "lm":  # so does lm.py
        return _lm(argv[1:])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list", help="show the experiment catalog")
    p.add_argument("--family", choices=experiments.FAMILIES)
    p.add_argument(
        "--sessions",
        action="store_true",
        help="print the Perich session keys, one per line (for `run --session`)",
    )
    p = sub.add_parser("run", help="train one experiment")
    p.add_argument("experiment", help="experiment id, e.g. nlp21-acorn (see `list`)")
    p.add_argument(
        "--seed", type=int, default=None, help="training seed (default: the experiment's)"
    )
    p.add_argument(
        "--session",
        default=None,
        metavar="KEY",
        help="Perich session to train on instead of CO-C 1 "
        f"(only {', '.join(experiments.session_ids())}; keys: `list --sessions`)",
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
    sub.add_parser("lm", help="pre-LM and post-LM scores of a language run (options: lm --help)")
    args = parser.parse_args(argv)
    if args.command == "list" and args.sessions and args.family:
        parser.error("list: --sessions cannot be combined with --family")
    if args.command == "run" and args.session is not None:
        _check_session(parser, args)
    {"list": _list, "run": _run}[args.command](args)


if __name__ == "__main__":
    main()
