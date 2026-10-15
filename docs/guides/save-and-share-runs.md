# Save, load and share runs

`acorn.train_model` returns a `TrainResult` in memory and never writes files. This guide covers writing a run to disk, loading it back, plotting it again, and sharing it as a pretrained pack.

## Save a run

```python
import acorn
from acorn.io import save_run

result = acorn.train_model(cfg)
save_run(result, "runs/nlp21")
```

The example scripts in `examples/` do this for you when you pass `--output-dir`:

```bash
python examples/nlp21_acorn.py --output-dir runs/nlp21
```

A run directory contains:

| File | Content |
|---|---|
| `checkpoint.pt` | Model weights, recipe and dataset keys |
| `metrics.json` | `TrainResult.metrics` |
| `history.jsonl` | One JSON record per training log entry |
| `decoder_<key>_best.pt` | The fitted decoder of each dataset (motor runs) |
| `<key>/plot_data/` | Prediction arrays for seen days (`seen.npz`) and unseen days (`unseen.npz`), with a manifest (motor runs) |
| `ctc_export_manifest.json`, `<key>_logits.pt` | Logits of each language session, for the language-model stage |
| `lm_metrics.json` | Language-model scores, when that stage ran |

## Load a run

```python
from acorn.io import load_run

result = load_run("runs/nlp21")
print(result.metrics)
```

`load_run` returns the metrics, history and plot data. To load the weights as well, pass a model built for the same recipe and datasets with `load_run(path, model=model)`, or use `acorn.io.load_checkpoint(path)` for the raw state dict. Runs written by earlier releases (with the old file and metric names) load transparently.

## Plot a saved run

The demo notebooks always train (or, for the language-model demo, download released models): they do not read saved runs. To look at a run you saved, load it and give it to `acorn.viz`, which accepts a loaded run like any other `TrainResult`:

```python
from acorn import viz
from acorn.io import load_run

result = load_run("runs/iwj")
viz.plot_seen_unseen_summary(result)
```

This needs the `plot` extra (`pip install "acorn[plot]"`).

## Share a pretrained pack

A pretrained pack is a folder with `config.json`, `metrics.json` and `model.safetensors`; it loads with `acorn.load_pretrained(path)`. Published packs and the loading API are described in [Pretrained models](../start/pretrained.md).

## Rescore a saved language run

A saved language run is also the input of the optional language-model stage, `acorn.lm.rescore_export("runs/nlp21")`. See [Language datasets](language-datasets.md#language-model-rescoring-optional).
