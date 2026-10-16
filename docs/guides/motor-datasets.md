# Motor datasets

The *motor datasets* are recordings from the motor cortex of rhesus macaques, decoded into hand movement or muscle activity. The paper uses them in two ways: four macaque datasets for zero-shot decoding across recording days, and the 111-session Perich corpus for robustness tests. This guide shows how to train and read each.

If you have not read it yet, [Seen and unseen days](../concepts/seen-and-unseen-days.md) explains the evaluation protocol that the scores below follow.

## The datasets

| Paper name | Dataset key | What is decoded | Recording days |
|---|---|---|---|
| CO-M | `co_m` | Hand kinematics, centre-out reaching (monkey M) | 11 |
| RT-M | `rt_m` | Hand kinematics, random-target reaching (monkey M) | 11 |
| IW-J | `iw_j` | EMG of 7 forearm muscles, isometric wrist task (monkey J) | 20 |
| PG-P | `pg_p` | EMG of forearm and hand muscles, power grasp (monkey P) | 9 |

Keys are case-insensitive, and `-` and `_` are interchangeable, so `"IW-J"`, `"iw_j"` and `"Iw_J"` all select the same dataset. Each macaque dataset has exactly one *seen day*, the first recording day: ACORN trains on its training trials only. The test trials of that day form the seen-day test set, and the test trials of every later day form the unseen-day test sets. All four datasets are downloaded from Google Drive; see [Data sources](data-sources.md).

### Perich sessions (111 sessions)

The Perich corpus has 111 reaching sessions from four monkeys. Keys follow `perich_<task>_<subject>_<n>`, and the paper writes the groups as `TASK-SUBJECT`:

| Group | Key pattern | Sessions |
|---|---|---|
| CO-C | `perich_co_c_1` … `perich_co_c_53` | 53 |
| RT-C | `perich_rt_c_1` … `perich_rt_c_15` | 15 |
| CO-J | `perich_co_j_1` … `perich_co_j_3` | 3 |
| CO-T | `perich_co_t_1` … `perich_co_t_6` | 6 |
| RT-T | `perich_rt_t_1` … `perich_rt_t_6` | 6 |
| CO-M | `perich_co_m_1` … `perich_co_m_22` | 22 |
| RT-M | `perich_rt_m_1` … `perich_rt_m_6` | 6 |

`CO` is centre-out reaching and `RT` is random-target reaching. In plots and logs a session is labelled `CO-C 1`. The downloaded files live under folders named in the older `SUBJECT-TASK` order (`perich/C-CO/`); you never need to touch them.

Unlike the macaque datasets, Perich is a **within-session** benchmark: every session is split into training and test trials, and models are scored on the test trials of the same sessions. There are no unseen days. The paper uses it to stress-test encoders with Gaussian noise and PGD attacks (see [Robustness evaluation](../concepts/robustness.md)).

## Train ACORN on one dataset

```python
import acorn

cfg = acorn.TrainConfig(
    dataset_keys=["iw_j"],
    n_batch=2500,                  # encoder steps
    n_decoder_batches=2500,        # decoder steps
    batch_size=1024,
    embedding_dim=64,              # size of the embedding
    hidden_dim=256,                # width of the encoder channels
    enc_optimizer="Adam",
    enc_lr=0.02,                   # encoder learning rate
    enc_lr_decay=0.1,              # decays linearly to 10% of its start value
    enc_grad_clip=5.0,             # gradient clipping, for stability
    zscore=True,                   # normalise the neural input
    decoder_keep_best=True,        # keep the best decoder weights seen while fitting
    decoder_val_checkpoint=False,
    adv=acorn.AdvConfig(enabled=True, eps=0.5, style="channel"),
)
result = acorn.train_model(cfg)
```

These are the settings of the [IW-J demo](../demos/index.md) and of `examples/macaque_iwj_acorn.py`. They make a short run, tuned to finish quickly. For the full schedule, run the matching experiment from [Reproduce the paper](../reproduce.md) (`macaque-iwj-acorn`). The library's default encoder learning rate is much smaller (3e-5), so set `enc_lr` explicitly, as above.

What the settings mean:

- `adv` turns on the adversarial term. `eps=0.5` is the radius of the ℓ2 ball and `style="channel"` draws one ball per neuron over the 36-bin input window. Set `enabled=False` to train plain contrastive **CEBRA** for comparison.
- `embedding_dim` is the embedding size *d* (64 in the paper), and `hidden_dim` is the width of the encoder channels (256 in the paper for the macaque datasets).
- `enc_optimizer`, `enc_lr`, `enc_lr_decay` and `enc_grad_clip` set how the encoder is optimised; `decoder_keep_best` and `decoder_val_checkpoint` set how the decoder is fitted.
- The default `recipe="offset36_gru"` is the multi-session model with a GRU decoder (*offset36* means a 36-bin receptive field). [Customize the model](customize-the-model.md) explains recipes.

[How ACORN trains](../concepts/how-acorn-trains.md) documents every field.

## Train ACORN-Multi

ACORN-Multi is one model trained jointly on several datasets. Pass several keys:

```python
cfg = acorn.TrainConfig(
    dataset_keys=["co_m", "rt_m", "iw_j", "pg_p"],
    adv=acorn.AdvConfig(enabled=True, eps=0.5, style="channel"),
    # ...same settings as above...
)
result = acorn.train_model(cfg)
```

Each dataset keeps its own input layer (*projection*) and decoder, and all of them share the encoder. The Perich corpus works the same way. With Perich sessions the paper uses `style="time_bin"` (one ball per time bin across neurons):

```python
keys = [f"perich_co_c_{i}" for i in range(1, 54)]   # the 53 CO-C sessions
# all 111 sessions: [k for k in acorn.list_datasets() if k.startswith("perich_")]
cfg = acorn.TrainConfig(
    dataset_keys=keys,
    hidden_dim=512,
    adv=acorn.AdvConfig(enabled=True, eps=0.5, style="time_bin"),
)
```

## Read the result

For the macaque datasets, `result.metrics` holds one entry per dataset under `"per_dataset"`:

| Key | Meaning |
|---|---|
| `r2_train` | R² on the training trials of the seen day |
| `r2_seen_test` | R² on the seen-day test set |
| `r2_unseen` | R² for each unseen day, as a dict from day index to score (index 0 is the seen day, so the keys start at 1) |
| `r2_mean_unseen` | Mean R² over the unseen days: the number to watch |
| `r2_all_days` | Mean of the seen-day test score and the unseen-day scores |

For example, `result.metrics["per_dataset"]["iw_j"]["r2_mean_unseen"]`. The top level also has `r2_mean_seen_test` and `r2_mean_all_days`, the means of `r2_seen_test` and `r2_all_days` across datasets. For Perich sessions there are no unseen days (`r2_unseen` is empty and `r2_mean_unseen` is NaN), so read `r2_seen_test`. Higher is better, and comparing `r2_seen_test` with `r2_mean_unseen` shows how well the model carries over to later days.

## Self-supervised training

By default the encoder is *supervised*: positives for the contrastive loss come from similar behaviour. To train the encoder with no behaviour labels at all, set `conditional="time"`; positives then come from nearby moments in time, and labels are used only afterwards to fit the decoder. See [How ACORN trains](../concepts/how-acorn-trains.md#step-1-contrastive-learning-in-the-cebra-style).

## Scripts and demos

- Demo notebooks (lighter settings; the IW-J and single-session Perich demos run on a free Colab GPU, the ACORN-Multi ones on one GPU): [IW-J](../demos/index.md), [ACORN-Multi on four macaque datasets](../demos/index.md), [Perich](../demos/index.md).
- One command per paper experiment, at its full schedule: [Reproduce the paper](../reproduce.md).

## Beyond the paper: rat hippocampus

:::{admonition} Not in the paper
:class: warning

The rat hippocampus data are the classic benchmark of CEBRA, the method ACORN builds on. They are **not** part of the paper. ACORN supports them as a supplementary example, and no paper result refers to them.
:::

Four rats are available under the keys `hippo_achilles`, `hippo_buddy`, `hippo_cicero` and `hippo_gatsby`. The task is to decode the animal's position on a linear track from hippocampal activity. The data are Figshare downloads (same URLs and checksums as CEBRA's benchmark).

```python
cfg = acorn.TrainConfig(dataset_keys=["hippo_achilles"])
result = acorn.train_model(cfg)
```

The matching demos are on the [demo gallery](../demos/index.md#beyond-the-paper).
