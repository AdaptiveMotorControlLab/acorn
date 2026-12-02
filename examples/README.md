# Examples

Demo notebooks to see ACORN work on real recordings, a command-line runner to reproduce the paper
(*Robust neural embeddings enable recalibration-free neural decoders*) and the paper's figures. New
to ACORN? Read [Why ACORN](https://adaptivemotorcontrollab.github.io/acorn/concepts/why-acorn.html) first.

| Where | What it is |
| --- | --- |
| [`notebooks/`](notebooks/README.md) | Demo notebooks, saved with their outputs. Start with `demo_macaque_com`. Run times and hardware: the [demo table](../README.md#demo-notebooks) and each notebook's Requirements table. |
| [`reproduction/`](reproduction/README.md) | Every ACORN experiment of the paper, one command each: `python examples/reproduction/run.py list`. |
| [`figures/`](figures/) | The paper's figures, one notebook each, saved with their outputs. |

## Demos

Grouped by dataset family.

- Macaque motor datasets: `demo_macaque_com` (ACORN on CO-M, seen day and 10 unseen days) and
  `demo_macaque_multi` (ACORN-Multi on CO-M, RT-M, IW-J and PG-P).
- Perich: `demo_perich_single` (four sessions, under a PGD attack) and `demo_perich_multi`
  (ACORN-Multi, clean, noisy and attacked).
- Language: `demo_nlp21` (handwriting, with decoded sentences), `demo_nlp21_lm` (released models
  rescored with a language model; needs Docker) and `demo_language_multi` (all four datasets).
- Hippocampus: `demo_hippocampus_single`, `demo_hippocampus_multi` and `demo_hippocampus_fast` (rat position decoding).

## Paper reproduction

```bash
export ACORN_DATA_DIR=/path/to/data     # where datasets are downloaded (default ./data)
export ACORN_DOWNLOAD_YES=1             # do not wait for the download confirmation prompt

python examples/reproduction/run.py list
python examples/reproduction/run.py run macaque-iwj-acorn --output-dir runs/iwj
```

[`reproduction/README.md`](reproduction/README.md) maps each paper figure and table to its
experiment ids; the docs-site version is [Reproduce the paper](../docs/reproduce.md). The scripts
are in the repository, not in the pip package: install from a clone with `pip install -e ".[dev]"`
(see [Installation](../docs/start/installation.md)). Language and macaque datasets need Dryad
credentials, see [Data sources](../docs/guides/data-sources.md).
