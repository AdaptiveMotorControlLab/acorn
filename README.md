# Acorn

Acorn trains a shared encoder on neural recordings from several sessions and
decodes either movement/EMG (one label per time bin) or brain-to-text
(handwriting/speech).

## Try it now

This repository is **private** until it is made public. Clone it with GitHub
access, then:

```bash
uv pip install -e ".[dev]"
```

`uv.lock` is gitignored; `uv sync --extra dev` is optional locally. Then
`pytest -q` (works with no datasets and no GPU).

Open the Jupyter demos in [`examples/notebooks/`](examples/notebooks/). The
index is [`examples/notebooks/README.md`](examples/notebooks/README.md).
Brain-to-text: [`examples/notebooks/demo_nlp21.ipynb`](examples/notebooks/demo_nlp21.ipynb)
(downloads ~3.6 GB of public Dryad data; two full GPU trainings, each 20,000
steps; many hours). Reaching, hippocampus, and macaque motor demos live in the
same folder.

To use Colab, put the repository on the VM first (clone with your GitHub
account, or upload a zip), **then** open or upload the notebook. Opening the
notebook from GitHub alone is not enough while the repo is private. A GitHub
Open-in-Colab badge can be added when this repository is public.

## Training from Python

Each `train_model` call starts a **full** training run (hours on a GPU; it
downloads data), not a quick sample. These snippets use library defaults
(`recipe="offset36_gru"` for Jango; `recipe="offset36_ctc"` for nlp21).
Macaque mgd14 / notes main is
[`examples/offset36_gru_advdec.py`](examples/offset36_gru_advdec.py)
(recipe `offset36_gru_advdec`).

```python
from acorn import TrainConfig, train_model

cfg = TrainConfig(dataset_keys=["jango"])
result = train_model(cfg)
```

```python
from acorn import SequenceTrainConfig, train_model

seq = SequenceTrainConfig(dataset_keys=["nlp21"])
result = train_model(seq)
```

API walkthrough: [Getting started](docs/getting_started.md). After a sequence
run, optional language-model rescoring:
[Language-model rescoring](docs/language_model.md).
Notes scripts and overlays: [Examples catalog](examples/README.md).

## Extending

- Time-bin dataset: [Adding a dataset](docs/adding_a_dataset.md)
- B2T / sequence dataset: [Adding a B2T dataset](docs/adding_a_b2t_dataset.md)
- Recipe: [Adding a recipe](docs/adding_a_recipe.md)
- Where data comes from: [Datasets](docs/data.md)

## Vendored dependencies

CEBRA and XDS are third-party trees in this repository (not PyPI deps).
`import acorn` puts the repo root on `sys.path` via `acorn.utils.vendor_path`
so `import cebra` and `from xds import lab_data` resolve here.
Inventory, licenses, and modifications: [THIRD_PARTY.md](THIRD_PARTY.md).

The MIT `LICENSE` at the repo root covers **only** first-party Acorn code.
`cebra/` and `xds/` keep their own terms.
