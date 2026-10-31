# Bring your own data

This guide is for recordings that are not one of the paper datasets. You register a dataset, which tells ACORN where the files are and how to read them. After that, your key works everywhere a built-in key does.

There are two kinds of dataset, matching the two kinds of label (see [Language decoding](../concepts/language-decoding.md) and [How ACORN trains](../concepts/how-acorn-trains.md)):

| Your labels are... | Example | Register with | Train with |
|---|---|---|---|
| time-binned: one label vector per neural time bin | cursor position, EMG, rat position | `DatasetSpec` | `TrainConfig` |
| sequences: a transcript shorter than the recording | handwriting, speech | `SequenceDatasetSpec` | `SequenceTrainConfig` |

## What ACORN needs from your data

1. Binned neural activity: an array of shape `(T, n_neurons)`, one row per time bin (spike counts or a smoothed rate).
2. Labels: for time-binned data an array `(T, n_labels)`; for sequence data a short integer array per trial (the transcript) plus a vocabulary.
3. Chronologically ordered sessions (recording days), so that earlier days can be seen and later days unseen. Train on the first days only; the later days must never be used for training, model selection or training statistics. See [Seen and unseen days](../concepts/seen-and-unseen-days.md).

## Time-binned datasets

A dataset belongs to a group (`perich`, `hippo` or `macaque`) that has a loader for one file format. The easiest case is a new session in a format that a group already reads:

1. Open the group module under `acorn/data/groups/` (`perich/`, `hippo/` or `macaque/`).
2. Add a `DatasetSpec` (macaque) or extend the group's session table (Perich sessions, hippocampus rats), so that the registry picks it up.
3. Put the files where that loader looks, or give the spec a Dryad DOI and archive filename.

The registry is built from the group modules when `acorn` is imported, so edit the module in a clone of the repository (installed with `pip install -e .`, see [Installation](../start/installation.md)); a spec added later from your own script is not seen by `TrainConfig`. A macaque-style spec goes into the `MACAQUE_SPECS` dictionary of `acorn/data/groups/macaque/__init__.py`, next to the specs of CO-M and RT-M:

```python
# acorn/data/groups/macaque/__init__.py, inside the MACAQUE_SPECS dictionary
"my_monkey": DatasetSpec(
    key="my_monkey",
    paper_name="My dataset",
    dataset_group="macaque",
    xds_name="MyMonkey_CO_2020_raw",   # folder name under the data directory
    num_days=10,                        # number of recording days
    expected_n_neurons=96,              # sanity check on the channel count
    use_smooth=True,
    xds_smooth=False,
    dryad_doi="10.5061/dryad.example",
    dryad_filename="MyMonkey_CO_2020.7z",
    approx_download_size_gb=1.0,
    file_type="7z",
    plot_type="co_reach",
    panel="E",
    title="My centre-out reaching",
    label_names=tuple(CURSOR_LABEL_NAMES),   # the six cursor columns, as for CO-M and RT-M
    pos_dims=(0, 1),
    train_enabled=True,
),
```

`CURSOR_LABEL_NAMES` (position, velocity and acceleration of the cursor, six columns), `IWJ_LABEL_NAMES` (7 EMG channels) and `PGP_LABEL_NAMES` (11 EMG channels) are defined in `acorn.data.registry` and already imported in that module. `label_names` must have one name for each label column that the loader returns. The macaque loader returns the six cursor columns for every XDS recording except IW-J, whose EMG preprocessing is written for that dataset, so a cursor task like CO-M works with a spec alone, and EMG recordings are loader work (next section).

Then train as usual:

```python
cfg = acorn.TrainConfig(dataset_keys=["my_monkey"])
```

Copy a neighbouring spec in the same group rather than mixing fields from different groups; the fields explain themselves best by example.

### A new file format

If your files are in a format no group reads (a different NWB layout, HDF5, NPZ...), extend the group's loader:

1. Still add a `DatasetSpec`, so that URLs, neuron counts and plot metadata stay in one place.
2. Teach the loader to parse the files and return `(spikes, labels)` with shapes `(T, n_neurons)` and `(T, n_labels)`.
3. Use the existing disk-cache helpers so that repeated runs are fast.
4. Add a small unit test that loads a tiny fixture.

The loaders for Perich and hippocampus assume the layouts of their public downloads; a different NWB schema or joblib payload is loader work, not just a registry entry.

## Sequence datasets

Register a `SequenceDatasetSpec` in `acorn/data/sequence/registry.py`:

```python
from acorn.data.sequence.registry import SEQUENCE_DATASET_REGISTRY, SequenceDatasetSpec
from acorn.data.sequence.vocabs import SPEECH_VOCAB

SEQUENCE_DATASET_REGISTRY["my_b2t"] = SequenceDatasetSpec(
    key="my_b2t",
    paper_name="My B2T",
    task_key="speech",             # sessions that share a CTC head use the same task key
    expected_n_features=256,       # sanity check; the runner infers the real count from the data
    num_classes=41,
    vocab=SPEECH_VOCAB,            # index 0 must be the CTC blank
    dryad_doi="10.5061/dryad....",
    dryad_filename="needed_file.tar.gz",   # or None if the DOI has a single archive
    extract_only=None,             # or ("Datasets/",) to skip bundled extras
    approx_download_size_gb=3.67,
)
```

Then add a loader under `acorn/data/sequence/loaders/` that returns a `SequenceSession`, and add it to the `LOAD_SEQUENCE_SESSION` dictionary of `acorn/data/sequence/loaders/__init__.py`. Copy the NLP21 loader: it shows the pattern. `NLP_VOCAB` is the vocabulary of the handwriting datasets and `SPEECH_VOCAB` that of the speech datasets; both are in `acorn.data.sequence.vocabs`.

Checklist for a sequence dataset:

- [ ] `SequenceDatasetSpec` with a `task_key`, a `vocab` whose index 0 is the CTC blank, and the download fields
- [ ] The loader returns collatable `(T, F)` features and `(L,)` integer labels
- [ ] The loader class has separate `train_split`, `validation_split` and `test_split` methods (do not alias one to another)
- [ ] The feature count is inferred from the data; `expected_n_features` only asserts
- [ ] `pytest tests/test_sequence_data.py tests/test_sequence_model.py -q` passes

## Where the data goes

Downloaded data lives under `ACORN_DATA_DIR` (default `./data`). If your files are local, put them in the folder the loader expects and no download happens. See [Data sources](data-sources.md).
