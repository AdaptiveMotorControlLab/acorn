# Acorn

Acorn is a multi-session [CEBRA](https://cebra.ai) encoder for neural recordings.
Two **label-format** families share the same trunk, InfoNCE criterion, PGD
primitives, and run-directory conventions: **time-bin-aligned** (one label
vector per neural bin; two-phase encoder then GRU decoder, MSE, R²) and
**sequence** (a shorter discrete transcript / B2T; joint CTC + InfoNCE, CER).

`train_model(config)` dispatches on the config class.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alijabbari00/acorn/blob/main/examples/demo_nlp21.ipynb)

## Install

```bash
uv pip install -e ".[dev]"
```

`uv.lock` is gitignored; `uv sync --extra dev` is optional locally. Then
`pytest -q` (works with no datasets and no GPU).

## Tutorials (paper defaults)

```python
from acorn import TrainConfig, train_model

cfg = TrainConfig(dataset_keys=["jango"], output_dir="runs/jango")
# train_model(cfg)
```

```python
from acorn import SequenceTrainConfig, train_model

seq = SequenceTrainConfig(dataset_keys=["nlp21"], output_dir="runs/nlp21")
# train_model(seq)
```

API walkthrough: [Getting started](docs/getting_started.md).
The NLP21 Colab is the **demo** (two 20k GPU runs, not a tutorial).

## Extending

- Time-bin dataset: [Adding a dataset](docs/adding_a_dataset.md)
- B2T / sequence dataset: [Adding a B2T dataset](docs/adding_a_b2t_dataset.md)
- Recipe: [Adding a recipe](docs/adding_a_recipe.md)

## Vendored dependencies

CEBRA and XDS are third-party trees in this repository (not PyPI deps).
`import acorn` puts the repo root on `sys.path` via `acorn.utils.vendor_path`
so `import cebra` and `from xds import lab_data` resolve here.
Inventory, licenses, and modifications: [THIRD_PARTY.md](THIRD_PARTY.md).

The MIT `LICENSE` at the repo root covers **only** first-party Acorn code.
`cebra/` and `xds/` keep their own terms.
