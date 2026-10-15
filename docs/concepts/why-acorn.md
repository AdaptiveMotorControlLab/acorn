# Why ACORN

Brain-computer interface (BCI) decoders lose accuracy as neural recordings drift from day to day, and ACORN is a training method that decodes new days accurately without collecting any new calibration data.

## The problem: recordings change, decoders do not

A BCI turns the activity of a population of neurons into something useful: a cursor position, a muscle command, or text. The mapping is learned from labelled recordings, where each stretch of neural activity is paired with what the person (or animal) was doing or trying to do.

For people with paralysis, intracortical BCIs can now restore communication by translating cortical activity directly into text or speech, at rates that bring them closer to everyday use. Making that practical needs decoders that stay reliable over days to months.

That is hard because neural recordings are **non-stationary**. From one session to the next:

- the electrode array samples a slightly different set of neurons,
- electrode impedance changes,
- background noise changes,
- and baseline population statistics shift.

Together these changes move the distribution of the recorded signal, a **distribution shift** that people also call **drift**. A decoder trained on yesterday's recording then performs worse today, even when the underlying neural code for the intended movement or word has not changed.

## Why recalibration is a burden

The standard remedy is **recalibration**: use data from the new session to realign the neural representation or retrain the decoder. It works, but it depends on new-session data, and that is costly:

- it takes time before the person can use the device,
- it interrupts communication,
- it needs supervised data (a labelled calibration block), which not every user can provide,
- and it can mean repeated sessions, or travel to a clinic, for people for whom that is already difficult.

Every day that starts with calibration is a day that starts with work instead of communication. The people who stand to benefit most from BCIs carry the largest part of that burden.

## The idea: recalibration-free, zero-shot decoding

A more practical decoder would work on a new session immediately, before any data from that session exist. This is **zero-shot decoding** (also called recalibration-free decoding). In the paper's definition, it means decoding a session the model has never seen, with no additional training, no calibration data, and no parameter updates.

Zero-shot decoding is plausible because behaviourally relevant structure in neural population activity appears to persist across sessions even while individual neural signals drift. A model that learns that stable structure, and ignores session-specific noise, should generalise to new sessions without ever seeing them.

## What ACORN is

ACORN (**A**dversarially **CO**ntrastive **R**obust **N**etwork) is a training framework for learning session-invariant neural representations. It combines the contrastive learning objective of [CEBRA](glossary.md) with adversarial training in a min-max formulation: an encoder maps windows of neural activity to embeddings, the contrastive objective organises those embeddings around task-relevant similarity, and training against small worst-case perturbations of the neural input (a PGD attack inside an ℓ2 ball of radius ε) makes the embedding less sensitive to nuisance variation. A decoder (a GRU, trained with a CTC loss for language and a mean-squared-error loss for movement) then reads the embeddings. ACORN comes in supervised and self-supervised variants, trained on one dataset or, as ACORN-Multi, jointly on several. [How ACORN trains](how-acorn-trains.md) explains each piece.

:::{figure} ../_static/figures/fig1_overview.png
:alt: Overview of ACORN on handwriting decoding. Panel A shows neural activity decoded into characters. Panel B shows a reference sample perturbed by PGD in embedding space. Panel C shows training on clean and perturbed samples. Panel D shows zero-shot decoding at test time with a language model refinement. Panels E to H show per-sentence error on seen and unseen days for NLP10 and NLP21.
:width: 100%
:figclass: al-on-dark

**Figure 1 (from the paper).** ACORN enables zero-shot handwriting decoding across recording days. (A) Neural activity during attempted handwriting is decoded into character sequences. Models are trained on early days; test trials from those days form the *seen-day test set*, and later days form the *unseen-day test set*. (B) Each time bin is a reference **R**, paired with a temporally nearby positive **P** and random negatives **N**. PGD perturbs **R** within an ℓ2 ball to maximise the contrastive loss. (C) The encoder is trained on clean and adversarial references; a decoder trained jointly with it maps embeddings to character sequences. (D) At test time ACORN decodes with frozen parameters; unseen days contribute no data or labels. A language model then refines the output. (E-H) Post-LM error per test sentence on NLP10 and NLP21; the first segment is the seen-day test set and each later segment is one unseen day.
:::

## What the paper reports

ACORN was tested on eight datasets: four of attempted handwriting and speech from people with paralysis (NLP10, NLP21, Speech24, Speech45), and four macaque motor datasets (CO-M, RT-M, IW-J, PG-P). No model ever sees a trial from an unseen day, and ACORN gets no calibration data from those days. Each headline number below names the two models it compares.

**Language decoding** (macro-averaged error over the four language datasets, lower is better):

| Model | All test days | Unseen days only |
|---|---|---|
| ACORN-Multi | 0.239 | 0.330 |
| ACORN | 0.254 | 0.350 |
| GRU-ADV (GRU with adversarial training, the lowest-error baseline) | 0.392 | 0.516 |
| CORP (the lowest-error previously published method) | 0.428 | 0.550 |

"All test days" pools the seen-day test set and the unseen-day test set; "unseen days only" is the number to watch (see [seen and unseen days](seen-and-unseen-days.md)). On all test days, ACORN-Multi's 0.239 against CORP's 0.428 is a 44.2% reduction. Each value is a macro-average over twelve dataset-and-metric combinations (CER or PER before the language model, and CER and WER after it), averaged over five training seeds.

**Motor decoding** (R², averaged over the evaluated sessions of the four macaque datasets, higher is better): ACORN-Multi reaches 0.572 and single-dataset ACORN 0.527, against 0.256 for CycleGAN. CycleGAN is the best-scoring of the methods that rely on recalibration, and it was given the unlabelled neural data of each later day to realign on. ACORN received no neural or behavioural data from any later day.

:::{note}
Against CycleGAN, both ACORN variants more than double the R², as the paper states (0.572 / 0.256 is about 2.2; 0.527 / 0.256 is about 2.1).
:::

## Scope of the results

The results hold in the following setting:

- **Same participant, task and array.** "Zero-shot" here means decoding unseen recording *sessions* of a participant, task and electrode array that were represented in training.
- **Offline evaluation.** The numbers come from recorded trials decoded offline, including the language-model stage.
- **Handwriting and speech.** Both are decoded zero-shot, and ACORN has lower error than the other methods in the paper's comparison (see [language decoding](language-decoding.md)).
- **Robustness tests are within-session.** The 111-session Perich experiments apply noise and attacks to the test trials of the training sessions (see [robustness evaluation](robustness.md)); unseen sessions are covered by the unseen-day results above.

:::{tip}
New here? The fastest way to see the idea working is a demo notebook. Start from the [demos](../demos/index.md) or the [quickstart](../start/quickstart.md), then return to the [next page](seen-and-unseen-days.md) to learn how to read the seen and unseen results.
:::

Next: [Seen and unseen days](seen-and-unseen-days.md)
