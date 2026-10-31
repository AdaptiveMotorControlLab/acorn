# Quickstart

This page trains ACORN on the macaque CO-M dataset and reads its seen-day and unseen-day R². Unseen days are recordings the model never trained on; see [Why ACORN](../concepts/why-acorn.md) for the idea and [seen and unseen days](../concepts/seen-and-unseen-days.md) for the protocol.

## Train ACORN on CO-M

These are the settings of the [CO-M demo](../demos/notebooks/demo_macaque_com.ipynb); use a GPU. The first call downloads the dataset from Dryad (about 0.7 GB) into `./data`, or into the folder named by `ACORN_DATA_DIR`. Dryad needs API credentials; see [Data sources](../guides/data-sources.md).

```python
import acorn

cfg = acorn.TrainConfig(
    dataset_keys=["co_m"],        # macaque dataset CO-M; several keys give ACORN-Multi
    n_batch=2500,                 # encoder steps
    n_decoder_batches=2500,       # decoder steps
    enc_optimizer="Adam", enc_lr=0.02, enc_lr_decay=0.1, enc_grad_clip=5.0, batch_size=1024,
    clb=True, decoder_keep_best=True,
    adv=acorn.AdvConfig(enabled=True, eps=0.5, style="channel"),  # enabled=False gives CEBRA
    seed=0, assume_yes=True,      # assume_yes: download without asking first
)
result = acorn.train_model(cfg)

scores = result.metrics["per_dataset"]["co_m"]
print(f"seen-day test R2: {scores['r2_seen_test']:.3f}")    # test trials of the training day
print(f"unseen-day R2   : {scores['r2_mean_unseen']:.3f}")  # mean over days never trained on
```

In the CO-M demo, this run scores R² 0.674 on the seen day and 0.661 averaged over the 10 unseen days: ACORN barely notices the month of drift. The demo's {term}`Baseline`, trained without the adversarial term, falls to −0.507 on those days.

:::{admonition} What each line means
:class: tip

- `dataset_keys`: which dataset or datasets to train on. One key gives single-dataset ACORN; several keys give ACORN-Multi.
- `adv`: the adversarial part. `eps` is the radius of the ℓ2 ball the attack may use, and `style` is the shape of that ball. Setting `enabled=False` gives plain contrastive training, which the paper calls CEBRA.
- `result.metrics`: scores on the seen-day test set (`r2_seen_test`) and on the unseen days (`r2_mean_unseen`).

See [How ACORN trains](../concepts/how-acorn-trains.md) for the full list of settings.
:::

For a quick end-to-end check, lower `n_batch` and `n_decoder_batches` to 500. [Reproduce the paper](../reproduce.md) runs each paper experiment with its full training schedule.

## No GPU or no time

- Open a [demo notebook](../demos/index.md): each is saved with its outputs, and most open in Colab. Start with the [CO-M demo](../demos/notebooks/demo_macaque_com.ipynb), which runs on a free Colab GPU in about 40 minutes.
- Load a pretrained model; nothing is trained or downloaded except the weights ([Pretrained models](pretrained.md)):

```python
result = acorn.load_pretrained("nlp21-acorn")   # ACORN trained on NLP21
print(result.metrics["cer_mean"])               # pre-LM character error rate on the NLP21 test set
```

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
