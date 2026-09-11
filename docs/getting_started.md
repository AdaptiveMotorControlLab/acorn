# Getting started

This is a **tutorial index** for the Python API. It shows how
`TrainConfig`, `SequenceTrainConfig`, and `train_model` look with **library
defaults**. It is not a demo runner and not a 4-step train.

The **demo** is the NLP21 Colab
([`examples/demo_nlp21.ipynb`](../examples/demo_nlp21.ipynb)) — two
paper-length GPU fits. Language-model numbers:
[`examples/demo_nlp21_lm.ipynb`](../examples/demo_nlp21_lm.ipynb).
Paper-length time-bin scripts:
[`examples/demo_time_bin.py`](../examples/demo_time_bin.py) (Jango, Drive
consent) and
[`examples/offset36_gru_advdec.py`](../examples/offset36_gru_advdec.py).

## Install

Clone-safe install (`uv.lock` is gitignored; `uv sync --extra dev` is optional
locally):

```bash
uv pip install -e ".[dev]"
pytest -q
```

## Label formats

Two **label-format** families share the same trunk, InfoNCE criterion, PGD
primitives, and run-directory conventions: **time-bin-aligned** (one label
vector per neural bin; two-phase encoder then GRU decoder; MSE / R²) and
**sequence** (a shorter discrete transcript / B2T; joint CTC + InfoNCE; CER).
`train_model(config)` dispatches on the config class. The two family runners
never import each other.

## Dataset catalog

`list_datasets()` is the sorted union of training-enabled keys. The in-memory
`demo` session is omitted (tests only).

```python
from acorn import list_datasets, list_recipes

print(list_datasets())
# ['jango', 'mihili_co', 'mihili_rt', 'nlp10', 'nlp21', 'pop', 'speech24', 'speech45']
print(list_datasets(label_format="time_bin_aligned"))
print(list_datasets(label_format="sequence"))
print(list_recipes())
```

Time-bin archives are Google Drive; sequence archives are Dryad. Downloads
prompt unless `ACORN_DOWNLOAD_YES=1` or `assume_yes=True`. Data lands in
`./data` (or `ACORN_DATA_DIR`).

## Time-bin API (paper defaults)

`TrainConfig` defaults include `n_batch=30000`, `n_decoder_batches=30000`,
`batch_size=256`, `recipe="offset36_gru"`, `device="auto"`.

```python
from acorn import TrainConfig, train_model

cfg = TrainConfig(dataset_keys=["jango"], output_dir="runs/jango")
# train_model(cfg)
```

## Sequence API (paper defaults)

`SequenceTrainConfig` defaults include `n_batch=20000`, `batch_size=16`,
`recipe="offset36_ctc"`, `device="auto"`.

```python
from acorn import SequenceTrainConfig, train_model

seq = SequenceTrainConfig(dataset_keys=["nlp21"], output_dir="runs/nlp21")
# train_model(seq)
```

Non-interactive Dryad: `assume_yes=True`. If Dryad returns 401/403, the
manual-download hint on `DryadDownloadError` is the fallback.

## Next

- [Adding a dataset](adding_a_dataset.md)
- [Adding a B2T dataset](adding_a_b2t_dataset.md)
- [Adding a recipe](adding_a_recipe.md)
