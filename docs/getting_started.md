# Getting started

Install Acorn, then train either a movement/EMG decoder or a brain-to-text
decoder with the Python API.

## Install

Clone the repository with GitHub access (it is private until it is public).
`uv.lock` is gitignored; `uv sync --extra dev` is optional locally:

```bash
uv pip install -e ".[dev]"
pytest -q
```

`pytest -q` works with no datasets and no GPU.

## Two kinds of experiments

Some recordings have a label for every time bin — cursor position, EMG, and
similar. Those train a shared encoder, then a GRU decoder (`TrainConfig`).
Others have a transcript of handwriting or speech that is shorter than the
neural timeline. Those train encoder and CTC decoder together
(`SequenceTrainConfig`). `train_model` picks the runner from the config class.

Worked brain-to-text experiment:
[`examples/demo_nlp21.ipynb`](../examples/demo_nlp21.ipynb). It downloads
~3.6 GB from public Dryad and runs two full GPU trainings (each 20,000 steps;
many hours). Already-computed language-model numbers (no Docker):
[`examples/demo_nlp21_lm.ipynb`](../examples/demo_nlp21_lm.ipynb).

Full movement-decoding scripts (Google Drive download; you confirm the prompt):
[`examples/demo_time_bin.py`](../examples/demo_time_bin.py) and
[`examples/offset36_gru_advdec.py`](../examples/offset36_gru_advdec.py).

## Dataset catalog

`list_datasets()` is the sorted union of training-enabled keys. The in-memory
`demo` session is omitted (tests only).

```python
from acorn import list_datasets, list_recipes

print(list_datasets())
print(list_datasets(label_format="time_bin_aligned"))
print(list_datasets(label_format="sequence"))
print(list_recipes())
```

Macaque XDS archives are Google Drive; Perich sessions are DANDI 000688 NWB
files; hippocampus files are Figshare joblib dumps; sequence archives are Dryad.
Downloads prompt unless `ACORN_DOWNLOAD_YES=1` or `assume_yes=True`. Data lands in
`./data` (or `ACORN_DATA_DIR`). If a Dryad download is blocked (401/403), follow
the manual-download URL in the error message.

## Time-bin API (library defaults)

`TrainConfig` defaults include `n_batch=30000`, `n_decoder_batches=30000`,
`batch_size=256`, `recipe="offset36_gru"`, `device="auto"`.

```python
from acorn import TrainConfig, train_model

cfg = TrainConfig(dataset_keys=["jango"])
result = train_model(cfg)
```

## Sequence API (library defaults)

`SequenceTrainConfig` defaults include `n_batch=20000`, `batch_size=16`,
`recipe="offset36_ctc"`, `device="auto"`.

```python
from acorn import SequenceTrainConfig, train_model

seq = SequenceTrainConfig(dataset_keys=["nlp21"])
result = train_model(seq)
```

Non-interactive Dryad: `assume_yes=True`. If the download is blocked, follow
the error's manual-download URL.

## Language-model rescoring (optional)

`train_model` returns greedy CER on `TrainResult.metrics` and logits in RAM.
To write a run directory (needed by `rescore_export`), use
`examples/save_run.py`. Then:

```python
from acorn.lm import rescore_export

report = rescore_export("runs/nlp21", assume_yes=True)
print(report["ngram_wer"], report["lm_wer"])
```

Needs Docker. The same step can run during export if you pass `use_lm=True` to
`export_all_sessions`. Walkthrough (what Docker does, NLP vs speech, disk and
RAM): [Language-model rescoring](language_model.md).

## Next

- [Language-model rescoring](language_model.md)
- [Adding a dataset](adding_a_dataset.md)
- [Adding a B2T dataset](adding_a_b2t_dataset.md)
- [Adding a recipe](adding_a_recipe.md)
