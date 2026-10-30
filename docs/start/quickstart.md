# Quickstart

This page gets you to a first result. Loading a pretrained model takes minutes; a demo or a short training run takes longer, and the first run downloads data. Pick one of three routes. All of them end with the same question: how well does the model do on days it never saw? That is the number that shows whether recalibration is needed (see [seen and unseen days](../concepts/seen-and-unseen-days.md)).

## Route 1: open a demo notebook

Open the [demo gallery](../demos/index.md) and pick a notebook. Every notebook is saved with its outputs, so you can read it without running it. To run one, use its Colab link (nothing to install on your machine; the language-model demo has none, because it needs Docker) or your own GPU. Each demo downloads its data and mostly trains with lighter settings than the paper. Check the notebook's Requirements table first: the macaque CO-M, NLP21, single-session Perich and hippocampus demos run on a free Colab GPU; the four-language-dataset demo needs a data-centre GPU for many hours, and the language-model demo needs Docker. A good first choice is the [macaque CO-M demo](../demos/index.md#motor-decoding-paper-datasets).

## Route 2: load a pretrained model

Nothing to train. A pretrained pack contains the encoder, the decoder and the metrics of a finished run:

```python
import acorn

result = acorn.load_pretrained("nlp21-acorn")   # ACORN trained on NLP21
print(result.metrics["cer_mean"])               # pre-LM character error rate on the NLP21 test set
```

More on what is published and how to use it: [Pretrained models](pretrained.md).

## Route 3: train a small run yourself

This trains ACORN on the macaque CO-M dataset with a handful of steps, so it finishes quickly. The first call downloads the dataset from Dryad (about 0.7 GB); `assume_yes=True` skips the confirmation prompt. Dryad needs API credentials; see [Data sources](../guides/data-sources.md).

```python
import acorn

cfg = acorn.TrainConfig(
    dataset_keys=["co_m"],     # the CO-M macaque dataset (see Data sources)
    n_batch=500,               # encoder steps (the paper's Methods use 20,000)
    n_decoder_batches=500,     # decoder steps
    adv=acorn.AdvConfig(enabled=True, eps=0.5, style="channel"),
    assume_yes=True,           # do not ask before downloading
)
result = acorn.train_model(cfg)

scores = result.metrics["per_dataset"]["co_m"]
print("seen-day test R2 :", scores["r2_seen_test"])
print("unseen-day R2    :", scores["r2_mean_unseen"])
```

This 500-step run is a quick end-to-end check. Increase `n_batch` and `n_decoder_batches` for a full run; [Reproduce the paper](../reproduce.md) runs each paper experiment with its full training schedule.

:::{admonition} What each line means
:class: tip

- `dataset_keys`: which dataset or datasets to train on. One key gives single-dataset ACORN; several keys give ACORN-Multi.
- `adv`: the adversarial part. `eps` is the radius of the ℓ2 ball the attack may use, and `style` is the shape of that ball. Setting `enabled=False` gives plain contrastive training, which the paper calls CEBRA.
- `result.metrics`: scores on the seen-day test set (`r2_seen_test`) and on the unseen days (`r2_mean_unseen`).

See [How ACORN trains](../concepts/how-acorn-trains.md) for the full list of settings.
:::

## Language datasets

Handwriting and speech decoding use `SequenceTrainConfig` instead:

```python
import acorn

cfg = acorn.SequenceTrainConfig(
    dataset_keys=["nlp21"],
    adv=acorn.AdvConfig(enabled=True, eps=0.8, style="channel"),
    assume_yes=True,
)
result = acorn.train_model(cfg)
```

The language datasets are also hosted on Dryad and need the same API credentials; see [Data sources](../guides/data-sources.md).

## Where next

- [Motor datasets guide](../guides/motor-datasets.md) and [language datasets guide](../guides/language-datasets.md)
- [Evaluation](../guides/evaluation.md): scores, noise and attack tests
- [Save and share runs](../guides/save-and-share-runs.md)
