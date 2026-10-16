# Reproduce the paper

Every paper experiment is a named entry in [`experiments.py`](experiments.py), trained at its
full schedule with one command and no script editing. Names follow the paper (ACORN,
ACORN-Multi, ACORN-RN, CEBRA = adversarial term off).

```bash
pip install -e ".[dev]"                  # from a clone of AdaptiveMotorControlLab/acorn
export ACORN_DATA_DIR=/path/to/data      # where datasets are downloaded
export ACORN_DOWNLOAD_YES=1              # do not wait for the download prompt

python examples/reproduction/run.py list                       # the catalog
python examples/reproduction/run.py run macaque-iwj-acorn --dry-run
python examples/reproduction/run.py run macaque-iwj-acorn --output-dir runs/iwj --seed 42
python examples/reproduction/run.py eval runs/iwj              # clean / Gaussian noise / PGD
```

## Commands

| Command | What it does |
|---|---|
| `run.py list [--family language\|motor\|perich]` | Print the experiments with their paper items. |
| `run.py run <id> [--seed N] [--output-dir DIR] [--steps-scale X] [--evaluate] [--dry-run]` | Train one experiment. `--steps-scale 0.01` is a quick check; `--dry-run` prints the resolved config and stops; `--evaluate` re-scores the saved time-bin run after training. |
| `run.py eval <run-dir> [--sigma 0.75] [--eps 0.5] [--steps 10]` | Re-score a saved motor or Perich run on clean input, Gaussian noise and a PGD attack, without training ([`evaluate.py`](evaluate.py)). |

The full experiment catalog, by paper figure and table, is on the
[Reproduce the paper](https://adaptivemotorcontrollab.github.io/acorn/reproduce.html) docs page
([source](../../docs/reproduce.md)); `run.py list` prints the same ids with a one-line summary.
