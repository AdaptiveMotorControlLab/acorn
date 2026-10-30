# Seen and unseen days

ACORN is evaluated on two kinds of recording days: seen days, whose training trials the model learned from, and unseen days, which it never touched, and the second number is the one that tells you whether recalibration is really unnecessary.

## The two kinds of day

A session is one recording day (in the code, one dataset key). Sessions are ordered in time, and the evaluation splits them chronologically.

Seen days are the sessions whose training trials were used to train the model. Each seen day is split into:

- a training partition, used to fit the model,
- a validation partition, carved out of the training trials and used to choose hyperparameters,
- a test partition, held out and never used for training.

The test partitions of all seen days together form the seen-day test set.

Unseen days are later sessions that were never used for training, model selection or normalisation. ACORN decodes them with frozen parameters: no recalibration, no labels, no neural data, and no new-session trials. Their trials form the unseen-day test set.

```text
 time ─────────────────────────────────────────────────────────────►

   SEEN DAYS (used for training)         UNSEEN DAYS (never used)
 ┌────────┬────────┬────────┬────────┐  ┌────────┬────────┬────────┐
 │ day 1  │ day 2  │  ...   │ day S  │  │ day S+1│  ...   │ day D  │
 ├────────┴────────┴────────┴────────┤  ├────────┴────────┴────────┤
 │ train  | validation | test         │  │   test only (no training) │
 └───────────────┬───────────────────┘  └───────────┬───────────────┘
                 │                                  │
          seen-day test set                 unseen-day test set
        (test trials, solid bars)          (decoded zero-shot, hatched bars)
```

Two details are worth keeping in mind:

- The split is chronological. Unseen days come after the seen days, so the unseen-day test set measures what happens as time passes and the recordings drift. That is exactly the situation a BCI user faces.
- Everything the model learns, including normalisation statistics, comes from seen-day training trials. Nothing from an unseen day leaks in.

## How each dataset is split

### Language datasets

For each language dataset, the recording days are divided chronologically into an earlier half (seen days) and a later half (unseen days). Each seen day is partitioned into training and test trials, and the test trials of all seen days form the seen-day test set. All trials of the unseen days form the unseen-day test set. Counts are sentences.

| Dataset | Task | Sessions | Seen days | Unseen days | Train / seen-test / unseen-test sentences |
|---|---|---|---|---|---|
| NLP10 | Handwriting (participant T5) | 10 | 1-5 | 6-10 | 388 / 40 / 539 |
| NLP21 | Handwriting (participant T5, about three years later) | 21 | 1-11 | 12-21 | 630 / 109 / 576 |
| Speech24 | Attempted speech (participant T12) | 24 | 1-12 | 13-24 | 4,160 / 400 / 480 |
| Speech45 | Attempted speech (participant T15) | 45 | 1-23 | 24-45 | 4,681 / 565 / 664 |

The unseen days cover a long stretch of time: NLP21 spans about 9.5 months and Speech45 about 20 months of recordings in total, the longest span among the datasets.

### Macaque motor datasets (CO-M, RT-M, IW-J, PG-P)

Each macaque dataset has a single seen day: the first recording day, called the source session. Every day is split 80/20 into training and test trials. ACORN is trained only on the training partition of day 1. Day 1's test partition is the seen-day test set, and the test partitions of all later days are the unseen-day test sets.

| Dataset | Target | Recording days | Day 1 train / test trials | Unseen-day test trials |
|---|---|---|---|---|
| CO-M | Hand kinematics (centre-out reaching, monkey M) | 11 | 147 / 35 | 400 |
| RT-M | Hand kinematics (random-target reaching, monkey M) | 11 | 140 / 35 | 364 |
| IW-J | EMG, 7 forearm muscles (isometric wrist, monkey J) | 20 | 132 / 30 | 791 |
| PG-P | EMG, forearm and hand muscles (power grasp, monkey P) | 9 | 69 / 17 | 308 |

Note the difference from the language datasets: on macaque data the unseen-day test sets use only the 20% test partition of each later day (the training partitions of later days are not part of ACORN's evaluation). ACORN-Multi is trained jointly on the day-1 training data of all four datasets.

:::{note}
The recalibration baselines (ADAN, CycleGAN, FDA) are additionally given the unlabelled training partition of each later day to realign on before they are tested on it. ACORN receives nothing from later days. Keep this asymmetry in mind when you compare: those baselines use information from the unseen days that ACORN does not.
:::

### Perich dataset (111 sessions): no unseen days

The Perich corpus is a within-session benchmark. It has 111 reaching sessions from four monkeys. Each session is split into training and test trials (21,865 training and 5,519 test trials in total, about 80/20), models are trained on the training trials, and they are evaluated on the test trials of the same sessions. ACORN-Multi is one model trained jointly on all 111 sessions.

So the Perich results do not involve unseen days. They are used to test robustness to synthetic noise and attacks, covered in [robustness evaluation](robustness.md).

## Why the unseen-day number is the one that matters

A BCI is used on days the training data never saw. The seen-day test set is easier: its test trials come from the same days as the training trials, so the statistics match. A model can score well there by leaning on session-specific quirks, which is precisely the shortcut that fails when the signal drifts.

The unseen-day test set removes that shortcut. A model that does well on it has shown that the embedding carries the behavioural signal across days, with no help from new data. That is what "recalibration-free" claims, so it is the number to compare when you evaluate ACORN or any alternative.

The seen-day number is still useful as a sanity check: a model that is poor on seen days is not yet learning the task. Comparing the two shows how well a method carries over to later days.

:::{tip}
In the paper, ACORN-Multi's macro-averaged language error is 0.097 on seen days and 0.330 on unseen days (lower is better). CORP, the lowest-error previously published method, has 0.155 on seen days and 0.550 on unseen days.
:::

## Reading the figures

In every ACORN figure, bars for unseen days are hatched and bars for seen days are solid, in the same colour. A divider line or bracket separates the seen-day segment from the unseen-day segments. Hatching is used for nothing else.

In code, results are reported separately for the seen-day test set and for each unseen day (for example the seen-day test R² and a per-day dictionary of unseen-day R²), so you can reproduce the same split in your own plots.

(motor-r2)=
## Reading R²

Every continuous decoder in ACORN is scored with R², the coefficient of determination: hand kinematics (macaque and Perich), muscle activity (EMG, macaque IW-J and PG-P), and position and direction (rat hippocampus). It compares the decoder's error with the spread of the true signal:

$$
R^2 = 1 - \frac{\sum_t (y_t - \hat y_t)^2}{\sum_t (y_t - \bar y)^2}
$$

- 1 is a perfect prediction.
- 0 is no better than always predicting the mean of the true signal.
- Values can be negative: the decoder is then worse than that constant guess. A collapse on a hard unseen day often shows up this way.
- Higher is better. A single day is noisy (few test trials), so read the trend over many unseen days, not one bar.

When the target has several dimensions (on CO-M, hand position, velocity and acceleration in x and y; on IW-J, one channel per EMG muscle), R² is computed for each dimension and the results are averaged with equal weight. For one day, it is computed over all of that day's test trials together.

Which numbers to quote:

- **Seen-day test R²**: the test trials of the training day. This is a sanity check (see above).
- **Mean unseen R²**: the plain mean of the per-day scores over the unseen days, each day counted once. This is the number that says whether the decoder survives without recalibration, and the one the demo summary tables put next to the seen-day score.
- **Per-day unseen R²**: one hatched bar per later day, in recording order. It shows *how* performance drifts. Don't read a single late day as the headline, because one day is noisy.

## Scope

Unseen means unseen sessions of a participant, task and electrode array that were represented in training (see [why ACORN](why-acorn.md)).

Next: [How ACORN trains](how-acorn-trains.md)
