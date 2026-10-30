# FAQ

Short answers. Each links to the page that explains more.

## About the method

### What does "recalibration-free" mean?

A decoder trained on earlier recording days is applied to a later day with frozen parameters: no new labelled data, no new neural data and no parameter updates from that day. See [Why ACORN](../concepts/why-acorn.md).

### Which new data can ACORN decode without recalibration?

Unseen sessions of a participant, task and electrode array that were represented in training: that is the setting of the paper's claim. See the scope notes in [Why ACORN](../concepts/why-acorn.md).

### How does ACORN relate to CEBRA?

ACORN is CEBRA-style contrastive learning plus adversarial training. "CEBRA" in the paper's tables is ACORN with the adversarial term removed; in code, set `AdvConfig(enabled=False)`. The CEBRA code is bundled inside the package, so you do not install it separately. See [How ACORN trains](../concepts/how-acorn-trains.md).

### What is ACORN-Multi?

One model trained jointly on several datasets: each dataset keeps its own input layer and decoder, and all share the encoder. Pass several dataset keys to train one. See [How ACORN trains](../concepts/how-acorn-trains.md#single-dataset-acorn-and-acorn-multi).

## Running it

### Do I need a GPU?

For training, yes in practice. Most demo notebooks run on a single GPU, and five of them say that a free Colab GPU is enough (IW-J, NLP21, Perich with one session and the two hippocampus demos), while the four-language-dataset demo trains at the paper's step count and needs a data-centre GPU for many hours; the scripts in `examples/` are written for one GPU, and the largest (language ACORN-Multi) needs a data-centre GPU. Loading a [pretrained model](../start/pretrained.md) works on a CPU. See [Installation](../start/installation.md#gpu-notes).

### How do I match the paper's scores?

The paper averages over five seeds, and most demo notebooks use lighter settings (fewer steps, fewer sessions, smaller models) and one seed. To run a paper experiment at its full schedule, use `examples/reproduction/run.py`; [Reproduce the paper](../reproduce.md) maps every figure and table to its experiment id.

### Are the rat hippocampus demos in the paper?

No. They use CEBRA's classic benchmark as a supplementary example and are labelled "Beyond the paper" everywhere. See [Motor datasets](../guides/motor-datasets.md#beyond-the-paper-rat-hippocampus).

### Motor or language: which config do I use?

Time-binned labels (cursor, EMG, position) use `TrainConfig` and report R². Transcripts (handwriting, speech) use `SequenceTrainConfig` and report error rates. `acorn.train_model` picks the runner from the config class. See [Language decoding](../concepts/language-decoding.md).

### Are the training error rates the paper's word error rates?

No. Training reports pre-LM character or phoneme error. The paper's headline numbers are post-LM, after the optional language-model stage. See [Language datasets](../guides/language-datasets.md#language-model-rescoring-optional).

### Can I skip training in a demo notebook?

The training demos always train, and the language-model demo downloads released models instead. To work without training, load a pretrained pack with `acorn.load_pretrained` ([Pretrained models](../start/pretrained.md)), or load a run you saved with `acorn.io.load_run` and plot it with `acorn.viz` ([Save, load and share runs](../guides/save-and-share-runs.md)).

## Data

### Why do the language and macaque datasets need a Dryad account?

Dryad serves file bytes only to authenticated API clients. Create a free API account and export two environment variables, or download the archives by hand. See [Data sources](../guides/data-sources.md#dryad-language-and-macaque-datasets).

### How do I use my own recordings?

Register a dataset (a `DatasetSpec` for time-binned labels or a `SequenceDatasetSpec` for transcripts) and, for a new file format, extend a loader. See [Bring your own data](../guides/bring-your-own-data.md).

## Project

### How do I cite ACORN?

See [Citing](citing.md).

### Where do I report a bug?

Open an issue at [github.com/AdaptiveMotorControlLab/acorn/issues](https://github.com/AdaptiveMotorControlLab/acorn/issues).
