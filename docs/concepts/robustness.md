# Robustness evaluation

ACORN is stress-tested with two perturbations applied to the test inputs, random Gaussian noise (σ = 0.75) and a worst-case PGD attack (ε = 0.5, 10 steps), to show that its embedding holds up when the input is corrupted.

## Why a second test

The [seen and unseen days](seen-and-unseen-days.md) protocol measures robustness to *natural* drift across recording days. Robustness tests ask a complementary question under controlled conditions: how well does decoding hold up when the input is deliberately corrupted by a known amount? Because the corruption is synthetic, you can sweep its size and compare models on equal terms.

:::{important}
In the paper, these tests are run on the 111-session **Perich dataset**, as a **within-session** benchmark: every session is split into training and test trials, and models are evaluated on the test trials of the sessions they were trained on. There are no unseen sessions in this experiment. The perturbations are applied **only at test time**; no model is trained on them.
:::

## The two stress tests

### Gaussian noise (σ = 0.75)

Independent Gaussian noise with standard deviation σ = 0.75, in normalised input units, is added to every input value of the test trials. This is a *random* corruption: it does not depend on the model. It measures how well the decoder tolerates unstructured noise such as extra measurement noise or small changes in baseline.

### Adversarial perturbation (PGD, ε = 0.5, 10 steps)

A 10-step ℓ2 PGD attack with radius ε = 0.5 is computed against **the model's own decoding loss**, through its full pipeline (projection, encoder and decoder). The perturbation is therefore the *worst case for the model under test*, not a fixed corruption: every model is attacked with a perturbation tailored to it. This measures how sensitive the full decoder is in the neighbourhood of each test input, and it is the same kind of perturbation that ACORN trains against, applied here to the decoder rather than to the contrastive loss.

:::{note}
Gaussian noise is *random* and PGD is *adversarial*; the two are not interchangeable. A model can tolerate a large amount of random noise and still be fragile to a small worst-case perturbation, and the reverse is possible too. Report both.
:::

## What the paper reports

Each model is evaluated under three conditions (clean, Gaussian noise, PGD), and the score is R² on the test trials, averaged over the 111 sessions (higher is better). For the supervised models:

| Model | Clean | Gaussian noise (σ = 0.75) | PGD (ε = 0.5, 10 steps) |
|---|---|---|---|
| ACORN-Multi | 0.751 | 0.716 | 0.597 |
| ACORN | 0.695 | 0.660 | 0.499 |
| CEBRA (behaviour-conditioned) | about 0.65 | about 0.35 | about 0.16 |

These are the "Mean" rows of the paper's per-session tables (negative R² values are clipped to -1 there). ACORN and ACORN-Multi lose about 0.035 R² under Gaussian noise and 0.15 to 0.2 under the attack, while CEBRA, which is ACORN without the adversarial term, loses about 0.3 and 0.5. The paper also reports a self-supervised scenario and further baselines (POYOP, POYOP-Multi, S5, LFADS, GPFA), and a sweep of σ from 0 to 1 and ε from 0 to 1 (Figure 10 of the paper). Several baselines degrade far more than CEBRA does.

:::{note}
The averages summarise the paper's per-session tables (Tables 14 to 16), which give the score of every session; look there when a single session matters to you.
:::

### A control: random noise instead of an attack (ACORN-RN)

To test whether the benefit comes from *any* perturbation or specifically from a *worst-case* one, the paper trains **ACORN-RN**: the same model, but with isotropic Gaussian noise projected onto the same ℓ2 ball in place of the PGD perturbation. On the unseen days of the macaque datasets (R², higher is better):

| Dataset | ACORN | ACORN-RN |
|---|---|---|
| CO-M | 0.665 | -0.324 |
| RT-M | 0.406 | -0.118 |
| IW-J | 0.693 | 0.290 |
| PG-P | 0.276 | -0.777 |

On the language datasets, unseen-day post-LM WER is also lower for ACORN than for ACORN-RN in every case (for example NLP10: 0.209 against 0.653). This points to the worst-case structure of the perturbation, not the noise itself, as the useful ingredient.

:::{note}
The control is read on the unseen days, the days a BCI is used on. The paper also lists the seen-day scores (for example CO-M: ACORN 0.685, ACORN-RN 0.749).
:::

## How to run the tests

The `acorn.eval` module provides one function for each test:

- a **Gaussian-noise evaluation** function, which adds noise with a chosen standard deviation to the test inputs, decodes them with the model and decoder, and returns R²;
- a **PGD attack evaluation** function, which runs an ℓ2 attack (10 steps by default) against the model and decoder you pass in and returns R² on the perturbed inputs.

The [API reference](../api/evaluation.md) lists the exact names and signatures, and the demo notebooks show them in use. Three practical points:

1. **Set the budget explicitly.** The default attack radius of the PGD evaluation function is smaller than the paper's ε = 0.5, so pass the radius (and the number of steps) you want to report.
2. **Noise is in input units.** σ = 0.75 is relative to the model's normalised inputs. Use the same preprocessing as in training.
3. **The noise draw is seeded.** The Gaussian evaluation uses a fixed default seed, so repeated calls draw the same noise. Pass different seeds if you want to average over noise draws.

To compare models fairly, apply the same test inputs, the same σ, and the same ε and number of steps to each, and run the clean condition on the same trials.

## How to read the results

- **Look at the drop, not only the level.** A model that starts higher can still drop more. Compare each model's perturbed score with its own clean score.
- **Compare with CEBRA first.** CEBRA shares ACORN's contrastive objective and encoder family but has no adversarial term, so the difference between them isolates the effect of adversarial training.
- **Use the attack as the strict test.** Gaussian noise is a mild test for some models. PGD is adaptive, so a decoder that passes it has no easy shortcut.
- **Mind clipping.** The paper's tables clip negative R² at -1, and its Figure 5 clips negative values at 0. A clipped bar means "worse than predicting the mean", not an exact value, and very large standard deviations on clipped entries are not interpretable.
- **Pair it with the unseen-day results.** These tests show robustness to synthetic corruption on test trials of the training sessions, and complement the unseen-day results.

In figures, the three conditions are labelled explicitly (clean, Gaussian, PGD). Hatched bars are reserved for unseen days.

Next: [Language decoding](language-decoding.md)
