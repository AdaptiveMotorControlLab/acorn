# Reproduce the paper

Every ACORN experiment of the paper, and the ablations it reports, is a named entry in the
registry under [`experiments/`](experiments/). One command trains it. Names follow the paper:
ACORN, ACORN-Multi and ACORN-RN (random noise in place of the worst-case perturbation).

```bash
pip install -e ".[dev]"                  # from a clone of AdaptiveMotorControlLab/acorn
export ACORN_DATA_DIR=/path/to/data      # where datasets are downloaded
export ACORN_DOWNLOAD_YES=1              # do not wait for the download prompt

python examples/reproduction/run.py list                       # the experiments
python examples/reproduction/run.py run macaque-iwj-acorn --dry-run
python examples/reproduction/run.py run macaque-iwj-acorn --output-dir runs/iwj
python examples/reproduction/run.py eval runs/iwj              # clean / Gaussian noise / PGD
```

The paper reports single-session ACORN and ACORN (SSL) on each of the 111 Perich sessions.
`perich-acorn` and `perich-acorn-selfsup` train on CO-C 1 by default; `--session KEY` picks
another, and `list --sessions` prints the keys:

```bash
for s in $(python examples/reproduction/run.py list --sessions); do
  python examples/reproduction/run.py run perich-acorn --session "$s" \
    --output-dir "runs/perich-acorn/$s" --evaluate
done
```

Use `perich-acorn-selfsup` for ACORN (SSL). The tables average 5 runs per session, so repeat with
`--seed`.

## Paper figures and tables

| Paper item | Experiment ids | Then |
|---|---|---|
| Language decoding error (NLP10, NLP21, Speech24, Speech45) | `nlp10-acorn`, `nlp21-acorn`, `speech24-acorn`, `speech45-acorn`, `language-acorn-multi` | `run.py lm <run-dir>` for the post-LM numbers |
| Zero-shot motor decoding (CO-M, RT-M, IW-J, PG-P) | `macaque-com-acorn`, `macaque-rtm-acorn`, `macaque-iwj-acorn`, `macaque-pgp-acorn`, `macaque-acorn-multi` | |
| Perich robustness and noise-strength and attack-strength sweeps | `perich-acorn`, `perich-acorn-selfsup`, `perich-acorn-multi`, `perich-acorn-multi-selfsup` | scores with `--evaluate` or `run.py eval <run-dir>` |
| The ACORN-RN ablation (ACORN against ACORN-RN) | `nlp10-acorn-rn`, `nlp21-acorn-rn`, `speech24-acorn-rn`, `speech45-acorn-rn`, `macaque-com-acorn-rn`, `macaque-rtm-acorn-rn`, `macaque-iwj-acorn-rn`, `macaque-pgp-acorn-rn` | |
| The 10-bin encoder ablation | `nlp10-acorn-offset10`, `nlp21-acorn-offset10`, `speech24-acorn-offset10`, `speech45-acorn-offset10`, `macaque-com-acorn-offset10`, `macaque-rtm-acorn-offset10`, `macaque-iwj-acorn-offset10`, `macaque-pgp-acorn-offset10` | |

## Commands

| Command | What it does |
|---|---|
| `run.py list [--family F \| --sessions]` | Print the experiments with their paper items, or with `--sessions` the 111 Perich session keys, one per line. |
| `run.py run <id> [--seed N] [--session KEY] [--output-dir DIR] [--steps-scale X] [--evaluate] [--dry-run]` | Train one experiment. Each has a default seed; `--seed` overrides it. `--session KEY` trains `perich-acorn` or `perich-acorn-selfsup` on that Perich session instead of CO-C 1. `--steps-scale 0.01` is a quick check; `--dry-run` prints the resolved config and stops; `--evaluate` scores a saved time-bin (Perich) run after training. |
| `run.py eval <run-dir> [--sigma 0.75] [--eps 0.5] [--steps 10]` | Score a saved time-bin run on clean input, Gaussian noise and a PGD attack, without training ([`evaluate.py`](evaluate.py)); writes `robustness.json`. |
| `run.py lm <run-dir>` | Rescore a saved language run with the language model ([`lm.py`](lm.py)); needs Docker. Prints pre-LM and post-LM CER and WER. |

## Layout

```text
reproduction/
├── run.py            the command line: list, run, eval, lm
├── experiments/      the registry, one file per family
│   ├── __init__.py
│   ├── language.py
│   ├── macaque.py
│   └── perich.py
├── evaluate.py       clean, Gaussian-noise and PGD scores of a saved time-bin run
└── lm.py             language-model rescoring of a saved language run
```

The docs-site version of this page is [Reproduce the paper](https://adaptivemotorcontrollab.github.io/acorn/reproduce.html)
([source](../../docs/reproduce.md)).
