# Pretrained models

A pretrained model is a finished ACORN run that you can load in one line, without downloading recordings or training. It is the fastest way to inspect a result.

```python
import acorn

result = acorn.load_pretrained("nlp21-acorn")
print(result.metrics["cer_mean"])   # pre-LM character error rate on the NLP21 test set
```

`load_pretrained(name, *, device="auto", repo_id=...)` returns a `TrainResult` with the model attached. `name` is either a sub-folder of a Hugging Face weights repository or the path of a local folder. It does not download neural recordings; evaluating the model on new data still needs the dataset (see [Data sources](../guides/data-sources.md)).

## What is in a pack

A pack is a folder with three files:

| File | Content |
|---|---|
| `config.json` | The configuration of the run, including its `recipe`; this decides how the model is rebuilt |
| `metrics.json` | The scores of the run |
| `model.safetensors` | The weights (stored in bfloat16, loaded as float32) |

## Published packs

| `name` | Method | Dataset |
|---|---|---|
| `nlp10-acorn` | ACORN | NLP10 |
| `nlp21-acorn` | ACORN | NLP21 |
| `nlp21-acorn-noadv` | CEBRA (ACORN without the adversarial term; see the [glossary](../concepts/glossary.md)) | NLP21 |

By default the packs are fetched from the Hugging Face repository [`MLAdaptiveIntelligence/acorn-weights`](https://huggingface.co/MLAdaptiveIntelligence/acorn-weights) (formerly `acorn-bci/acorn-weights`). Pass `repo_id="your-org/your-weights"` to use another repository, or give a local folder:

```python
result = acorn.load_pretrained("runs/my-pack", device="cpu")
```

Both language packs (recipe `offset36_ctc`) and motor packs (recipes `offset36_gru` and `offset36_cebra`) can be loaded this way.

## What to do with a loaded model

- Rescore its output with a language model: the [NLP21 language-model demo](../demos/index.md) does exactly this, and the [language datasets guide](../guides/language-datasets.md) explains the stage.
- Compare ACORN against the CEBRA pack on the same unseen days: [Evaluation](../guides/evaluation.md).
- Package your own run as a pack: [Save and share runs](../guides/save-and-share-runs.md).
