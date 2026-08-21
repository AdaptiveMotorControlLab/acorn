# Adding a dataset

All training-facing dataset metadata lives in one place:
[`acorn/data/registry.py`](../acorn/data/registry.py).

## Case A — Same on-disk format as an existing dataset (recommended)

If your data is already in **XDS-raw** (like Jango / Mihili) or **Pop pickle**
format, you only need one new `DatasetSpec` entry.

1. Open `acorn/data/registry.py`.
2. Append a new entry to `DATASET_REGISTRY`:

```python
DATASET_REGISTRY["my_monkey"] = DatasetSpec(
    key="my_monkey",
    xds_name="MyMonkey_CO_2020_raw",   # folder / archive name under DATA_DIR
    num_days=10,
    n_neurons=96,                     # defaults to 96 if omitted
    use_smooth=True,                  # Offset36 input Gaussian smoothing
    xds_smooth=False,                 # XDS loader smoothing flag
    gdrive_url="https://drive.google.com/file/d/.../view?usp=sharing",
    file_type="7z",
    # Plot / figure defaults
    plot_type="co_reach",             # "emg" | "co_reach" | "rt_reach"
    panel="E",
    title="My CO reach",
    label_names=tuple(CURSOR_LABEL_NAMES),
    pos_dims=(0, 1),                  # for reach plots
    dayk_override=9,                  # optional showcase day-k index
    train_enabled=True,               # False → downloadable but hidden from --datasets
)
```

3. Put (or download) the data under `DATA_DIR` so
   `DatasetLoader` can find day files for `MyMonkey_CO_2020_raw`.
4. Run:

```bash
python run.py --datasets my_monkey --output-dir smoke_my_monkey --seed 42
# or, after install: acorn --datasets my_monkey --output-dir smoke_my_monkey --seed 42
```

That is it. `DatasetLoader` lookup tables, CLI choices, loading flags, and plot
defaults are all derived from `DATASET_REGISTRY`.

### Checklist

- [ ] `DatasetSpec` added with `train_enabled=True`
- [ ] `n_neurons` matches the spike channel count
- [ ] `use_smooth` / `xds_smooth` match the preprocessing you want
- [ ] Plot fields filled (`plot_type`, `label_names`, channels or `pos_dims`)
- [ ] `pytest tests/test_dataset_registry.py` passes

## Case B — Genuinely new file format

A new binary / HDF5 / NPZ layout cannot be abstracted by the registry alone —
you must teach `DatasetLoader` how to parse it.

1. Still add a `DatasetSpec` (so URLs / neuron counts / plot meta stay centralized).
2. Extend [`acorn/data/loader.py`](../acorn/data/loader.py):
   - Add a branch in `load_dataset_day` (and helpers as needed) that detects your
     format (e.g. by `xds_name` or a new `file_format` field on `DatasetSpec`).
   - Return `(spikes, labels)` with the same shapes the rest of the pipeline
     expects: spikes `(T, n_neurons)`, labels `(T, n_labels)`.
3. Prefer caching via the existing `_save_to_disk_cache` helpers so repeated
   runs stay fast.
4. Add a small unit test that loads a tiny fixture (or mocks the parser).

Keep format-specific parsing inside `loader.py`; keep everything else
(keys, days, plot meta) in the registry.

## Tips for first-time users

- Default datasets used by `runai_ctl.py` are the four with
  `train_enabled=True` excluding download-only entries like `chewie_co`.
- `DATA_DIR` defaults to `/data/hossein/data` (see `acorn/utils/constants.py`).
  Override with `ACORN_DATA_DIR=/path/to/data`.
- After adding a dataset, smoke-test with a tiny budget:

```bash
python run.py --datasets my_monkey --nBatch 50 --n-decoder-batches 50 \
  --output-dir smoke_new_ds --seed 42
```
