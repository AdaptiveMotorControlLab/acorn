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

Worked Jupyter demos:
[`examples/notebooks/`](../examples/notebooks/). Brain-to-text:
[`examples/notebooks/demo_nlp21.ipynb`](../examples/notebooks/demo_nlp21.ipynb)
downloads ~3.6 GB from public Dryad and runs two full GPU trainings (each 20,000
steps; many hours). Already-computed language-model numbers (no Docker):
[`examples/notebooks/demo_nlp21_lm.ipynb`](../examples/notebooks/demo_nlp21_lm.ipynb).
Reaching, hippocampus, and macaque motor notebooks are in the same folder.

Library-default Jango script (recipe `offset36_gru`, Google Drive; you confirm
the prompt): [`examples/demo_time_bin.py`](../examples/demo_time_bin.py).
Macaque mgd14 / notes main (recipe `offset36_gru_advdec`):
[`examples/offset36_gru_advdec.py`](../examples/offset36_gru_advdec.py).
Perich/Hippo notes scripts live in the [Examples catalog](../examples/README.md).

## Dataset catalog

`list_datasets()` is the sorted union of training-enabled keys. The in-memory
`demo` session is omitted (tests only).

```python
from acorn import list_datasets, list_recipes

print(list_datasets())
print(list_datasets(label_format="time_bin_aligned"))
print(list_datasets(label_format="sequence"))
print(list_recipes())
['hippo_achilles', 'hippo_buddy', 'hippo_cicero', 'hippo_gatsby', 'jango', 'mihili_co', 'mihili_rt', 'nlp10', 'nlp21', 'perich_c_co_1', 'perich_c_co_10', 'perich_c_co_11', 'perich_c_co_12', 'perich_c_co_13', 'perich_c_co_14', 'perich_c_co_15', 'perich_c_co_16', 'perich_c_co_17', 'perich_c_co_18', 'perich_c_co_19', 'perich_c_co_2', 'perich_c_co_20', 'perich_c_co_21', 'perich_c_co_22', 'perich_c_co_23', 'perich_c_co_24', 'perich_c_co_25', 'perich_c_co_26', 'perich_c_co_27', 'perich_c_co_28', 'perich_c_co_29', 'perich_c_co_3', 'perich_c_co_30', 'perich_c_co_31', 'perich_c_co_32', 'perich_c_co_33', 'perich_c_co_34', 'perich_c_co_35', 'perich_c_co_36', 'perich_c_co_37', 'perich_c_co_38', 'perich_c_co_39', 'perich_c_co_4', 'perich_c_co_40', 'perich_c_co_41', 'perich_c_co_42', 'perich_c_co_43', 'perich_c_co_44', 'perich_c_co_45', 'perich_c_co_46', 'perich_c_co_47', 'perich_c_co_48', 'perich_c_co_49', 'perich_c_co_5', 'perich_c_co_50', 'perich_c_co_51', 'perich_c_co_52', 'perich_c_co_53', 'perich_c_co_6', 'perich_c_co_7', 'perich_c_co_8', 'perich_c_co_9', 'perich_c_rt_1', 'perich_c_rt_10', 'perich_c_rt_11', 'perich_c_rt_12', 'perich_c_rt_13', 'perich_c_rt_14', 'perich_c_rt_15', 'perich_c_rt_2', 'perich_c_rt_3', 'perich_c_rt_4', 'perich_c_rt_5', 'perich_c_rt_6', 'perich_c_rt_7', 'perich_c_rt_8', 'perich_c_rt_9', 'perich_j_co_1', 'perich_j_co_2', 'perich_j_co_3', 'perich_m_co_1', 'perich_m_co_10', 'perich_m_co_11', 'perich_m_co_12', 'perich_m_co_13', 'perich_m_co_14', 'perich_m_co_15', 'perich_m_co_16', 'perich_m_co_17', 'perich_m_co_18', 'perich_m_co_19', 'perich_m_co_2', 'perich_m_co_20', 'perich_m_co_21', 'perich_m_co_22', 'perich_m_co_3', 'perich_m_co_4', 'perich_m_co_5', 'perich_m_co_6', 'perich_m_co_7', 'perich_m_co_8', 'perich_m_co_9', 'perich_m_rt_1', 'perich_m_rt_2', 'perich_m_rt_3', 'perich_m_rt_4', 'perich_m_rt_5', 'perich_m_rt_6', 'perich_t_co_1', 'perich_t_co_2', 'perich_t_co_3', 'perich_t_co_4', 'perich_t_co_5', 'perich_t_co_6', 'perich_t_rt_1', 'perich_t_rt_2', 'perich_t_rt_3', 'perich_t_rt_4', 'perich_t_rt_5', 'perich_t_rt_6', 'pop', 'speech24', 'speech45']
['offset36_cebra', 'offset36_ctc', 'offset36_gru', 'offset36_gru_advdec']
```

Macaque XDS archives are Google Drive; Perich sessions are DANDI 000688 NWB
files; hippocampus files are Figshare joblib dumps; sequence archives are Dryad.
Downloads prompt unless `ACORN_DOWNLOAD_YES=1` or `assume_yes=True`. Data lands in
`./data` (or `ACORN_DATA_DIR`). Sources, layouts, and Dryad client credentials:
[Datasets](data.md).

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
`recipe="offset36_ctc"`, `device="auto"`. One dataset versus all four Dryad
corpora (NLP10, NLP21, Speech24, Speech45) uses the same recipe; Multi is
all four.

```python
from acorn import SequenceTrainConfig, train_model

seq = SequenceTrainConfig(dataset_keys=["nlp21"])
result = train_model(seq)
```

Non-interactive Dryad: `assume_yes=True` plus API env vars. See [Datasets](data.md).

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

- [Demo notebooks](../examples/notebooks/)
- [Examples catalog](../examples/README.md)
- [Language-model rescoring](language_model.md)
- [Datasets](data.md)
- [Adding a dataset](adding_a_dataset.md)
- [Adding a B2T dataset](adding_a_b2t_dataset.md)
- [Adding a recipe](adding_a_recipe.md)
