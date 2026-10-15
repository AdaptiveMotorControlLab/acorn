# How ACORN trains

ACORN trains an encoder with a contrastive loss on both clean and adversarially perturbed neural activity, and then trains a decoder on the resulting embeddings; this page explains each part in plain language first and gives the equations at the end.

## The big picture

Training has three ingredients.

1. **A contrastive encoder.** It maps a short window of neural activity to an *embedding*, a 64-dimensional vector, so that moments with similar behaviour land close together. This is the CEBRA recipe.
2. **A worst-case perturbation.** While training, ACORN also feeds the encoder a slightly corrupted copy of each input, chosen to hurt the contrastive loss as much as possible. The encoder must keep its embedding geometry anyway. This is what discourages it from relying on fragile, session-specific features.
3. **A decoder.** A small GRU reads the embeddings and outputs the behaviour: characters or phonemes for language (trained with a CTC loss), movement or muscle activity for motor tasks (trained with mean-squared error).

At test time nothing adapts. The encoder, the projection and the decoder are frozen, and a new day is decoded as is. PGD is used only during training and adds no cost at inference.

## Step 1: contrastive learning, in the CEBRA style

Contrastive learning shapes the embedding space by comparing samples. For each training example ACORN draws three kinds of sample:

- a **reference** *x*: the window of activity around a time bin,
- a **positive** *x*⁺: a sample that should embed close to the reference,
- a set of **negatives** *N*: random samples that should embed far away.

The **InfoNCE** loss pulls the reference and its positive together and pushes the negatives away, using cosine similarity between embeddings. A **temperature** τ controls how sharp that comparison is (the paper uses τ = 0.4). The embedding has **d = 64** dimensions and is normalised onto the unit hypersphere.

What counts as a positive depends on the auxiliary variable:

| Mode | Positive is... | Needs behaviour labels for the encoder? |
|---|---|---|
| **Supervised** (behaviour-conditioned) | a sample with a similar behavioural variable (the same category for discrete labels, nearby values for continuous ones) | yes |
| **Self-supervised** (time-contrastive) | a sample from a nearby moment in time | no |

"Supervised" and "self-supervised" describe the *encoder* only. Every configuration still fits a decoder with labels, because decoding needs one. In the self-supervised mode the encoder is trained with no labels at all and then frozen, and labels are used only afterwards to fit the decoder on the frozen embedding. The self-supervised mode matters for people who cannot supply behavioural labels, such as patients with locked-in syndrome.

For the language datasets, sentence labels are not aligned to time bins, so positives are drawn by time and the encoder is trained jointly with the CTC decoding loss (see [language decoding](language-decoding.md)).

## Step 2: the adversarial objective

Adversarial training asks for more than accuracy on the data you have. It asks for accuracy in a neighbourhood around each sample.

For each reference *x*, ACORN looks for a perturbation δ, constrained to an **ℓ2 ball** of radius ε (so the size of δ is at most ε), that *maximises* the contrastive loss. It finds it with **projected gradient descent (PGD)**: take a few steps in the direction that increases the loss most, and after each step project back into the ball if the perturbation has grown too large. The paper uses **10 steps**. The perturbed reference *x*ᵃᵈᵛ = *x* + δ is then required to keep the same relation to its positive and negatives as the clean reference does. The encoder is trained on **both** the clean and the adversarial reference.

A few points that are easy to miss:

- Only the **reference** is perturbed. The positive and the negatives stay clean.
- No gradient flows through the PGD steps. The perturbation is generated with the encoder held fixed and then treated as a constant.
- ε is the **budget**: larger values mean a stronger, more disruptive perturbation. The paper uses ε = 0.8 for the language datasets and ε = 0.5 for the macaque and Perich datasets.

**Why does this help with drift?** The adversarial perturbations are a stand-in for the shifts that drift produces. This is not because drift is adversarial; it is because features that are fragile under worst-case perturbations also tend to be fragile under ordinary drift. A first-order argument shows that adversarial training acts as a *sensitivity regulariser*: it adds a penalty that grows with how steeply the loss changes when the input changes a little. The encoder is therefore steered towards features that are stable.

Removing the adversarial term gives plain contrastive training, which is what the paper calls **CEBRA**. In the paper's experiments, replacing the adversarial perturbation with random noise of the same magnitude (ACORN-RN) does not give the same benefit (see [robustness evaluation](robustness.md)).

## Step 3: encoder and decoders

**Encoder (offset36).** The encoder is a light-weight convolutional network, so it stays deployable in real time. It is the 36-sample receptive-field variant of the CEBRA encoder: each embedding is computed from a window of 36 consecutive time bins (18 before and 17 after the reference bin; with the 50 ms bins of the macaque data, that is 1.8 s). It uses channel dropout (p = 0.1), GELU nonlinearities and 16 residual blocks.

**Projection (one per source).** Different recordings have different numbers of neurons. A **source** is a set of recordings that share the same channels. Each source gets its own lightweight **projection**, a single convolutional layer that maps its channels onto a common width, followed by one shared encoder. This is what lets one model learn from recordings with different neuron counts.

**Decoder.** A multi-layer GRU (dropout 0.4 between layers) followed by a linear read-out. For the **language** datasets it is trained with the CTC loss, because transcripts are not aligned to time bins. For the **motor** datasets it is trained with mean-squared error against the aligned kinematics or EMG.

**Frozen encoder or end-to-end.** There are two regimes. In the *frozen-encoder* regime the encoder is trained first on the contrastive objective alone, then held fixed while the decoder is fitted. In the *end-to-end* regime the decoding loss also shapes the encoder, which is what the sentence-level CTC targets use.

## Single-dataset ACORN and ACORN-Multi

- **Single-dataset ACORN** is trained on one dataset. With one source, the projection is simply the first layer of the encoder.
- **ACORN-Multi** is one model trained jointly on several datasets. Each source keeps its own projection (and its own decoder by default), and the encoder is shared. At each training step one source is sampled, and the step updates the shared encoder and that source's projection and decoder only.

```{raw} html
<figure class="acorn-video-figure">
  <video class="acorn-video" muted loop playsinline preload="none" poster="../_static/media/acorn-multi-motor-poster.webp" width="1280" height="694" aria-label="Animation of ACORN-Multi on two motor datasets. Each spike raster enters through its own input layer, one shared encoder maps both into a three-dimensional embedding, and a decoder per dataset predicts the cursor path, drawn dashed against the true solid path.">
    <source src="../_static/media/acorn-multi-motor.mp4" type="video/mp4">
  </video>
  <figcaption>ACORN-Multi on two motor datasets. Each dataset's spike raster enters through its own projection (the input layer, in yellow), one shared encoder <i>f</i> embeds both, and a decoder per dataset (<i>g</i><sub>1</sub>, <i>g</i><sub>2</sub>) predicts the cursor path. Solid: true path. Dashed: predicted path.<span class="acorn-video-open"><a href="../_static/media/acorn-multi-motor.mp4">Open full size</a></span></figcaption>
</figure>
```

In the paper's results, ACORN-Multi uses one encoder trained jointly on all four language datasets (or on the first-session data of all four macaque datasets), and on the Perich corpus a single model trained jointly on all 111 sessions.

## Which setting controls what

| Concept | Config field | Paper value |
|---|---|---|
| Perturbation budget ε (radius of the ℓ2 ball) | `AdvConfig.eps` | 0.8 (language), 0.5 (macaque, Perich) |
| Number of PGD steps M | `AdvConfig.steps` | 10 |
| Geometry of the ball (one ball per sample, per channel or per time bin) | `AdvConfig.style` | see the note below |
| PGD step size α | `AdvConfig.alpha` | ε/5 in the paper; a family default if unset |
| Adversarial term on or off (off gives CEBRA-style training) | `AdvConfig.enabled` | on |
| InfoNCE temperature τ | `TrainConfig.temperature` | 0.4 |
| Embedding dimension d | `TrainConfig.embedding_dim` | 64 |
| Encoder channel width d<sub>h</sub> (not the GRU size) | `TrainConfig.hidden_dim` | 256 (language, macaque), 512 (Perich) |
| Supervised or self-supervised positives | `TrainConfig.conditional` | `"time_delta"` (behaviour, supervised) or `"time"` (self-supervised) |
| Positive time offset | `TrainConfig.offset` | 4 bins |
| Model and training setup | `TrainConfig.recipe` | `offset36_gru` (motor), `offset36_ctc` (language) |
| Which sources to train on (one gives single-dataset ACORN, several give ACORN-Multi) | `TrainConfig.dataset_keys` | |

The language configuration (`SequenceTrainConfig`) shares `AdvConfig`, `embedding_dim`, `hidden_dim` and `temperature`; positives there are always time-based, so it has no `conditional` field.

:::{note}
**Geometry of the ball.** The paper's equations write a single ℓ2 ball around the window (that is the `global` style). The scripts that reproduce the paper use finer-grained balls: `channel` (one ball per neuron over the 36-bin window) for the macaque and language datasets, and `time_bin` (one ball per time bin, across neurons) for Perich. The value of ε is not directly comparable between styles, so keep it together with `style` when you report a setting.
:::

:::{note}
**How the code applies the objective.** The paper writes the training loss as a single sum of the clean and adversarial terms. The code applies them as **two optimizer steps** per iteration, one on the clean contrastive loss and one on the adversarial loss, rather than one step on the sum. PGD also starts from a **random point inside the ball**, as in the reference implementation, whereas the paper's equation starts from δ⁽⁰⁾ = 0. Both are standard variants of the same objective.
:::

:::{note}
**Where ε comes from.** The paper also describes a data-dependent budget, ε = ρ·r, derived from half the smallest distance between two samples, so that a perturbed reference is never closer to another sample than to its origin. The reported runs use the fixed values above (`AdvConfig.eps_mode` selects between the two). Treat the fixed value as the setting to reproduce.
:::

## In detail: the equations

::::{dropdown} Show the math

**Contrastive loss.** For an encoder *f*, cosine similarity φ(u, v) = uᵀv / (‖u‖‖v‖), temperature τ > 0, a reference *x*, a positive *x*⁺ and *B* negatives *N* = {x⁻ₖ}:

$$
\mathcal{L}_{\mathrm{CL}}(x, x^{+}, N) = -\frac{\phi\big(f(x), f(x^{+})\big)}{\tau}
+ \log \sum_{k=1}^{B} \exp\!\left(\frac{\phi\big(f(x), f(x^{-}_{k})\big)}{\tau}\right).
$$

**PGD inside an ℓ2 ball.** Let Π<sub>ε</sub> be the Euclidean projection onto {δ : ‖δ‖₂ ≤ ε}, α the step size and M the number of steps. Starting from δ⁽⁰⁾ (zero in the paper; random in the code),

$$
\delta^{(m+1)} = \Pi_{\epsilon}\!\left[\delta^{(m)} + \alpha\,
\frac{\nabla_{\delta}\,\mathcal{L}_{\mathrm{CL}}\big(x+\delta^{(m)}, x^{+}, N\big)}
{\big\|\nabla_{\delta}\,\mathcal{L}_{\mathrm{CL}}\big(x+\delta^{(m)}, x^{+}, N\big)\big\|_{2}}\right],
\qquad m = 0, \dots, M-1,
$$

and the adversarial reference is $x^{\mathrm{adv}} = x + \delta^{(M)}$. Only the reference is perturbed. If the gradient vanishes, the perturbation is left unchanged.

**The ACORN objective.** The encoder minimises the contrastive loss on the clean and on the adversarial reference, each against the same positive and negatives:

$$
\mathcal{L}_{\mathrm{ACORN}} = \mathcal{L}_{\mathrm{CL}}(x, x^{+}, N) + \mathcal{L}_{\mathrm{CL}}(x^{\mathrm{adv}}, x^{+}, N).
$$

This is the min-max problem, with the inner maximisation approximated by PGD:

$$
\min_{\theta}\; \mathbb{E}\Big[\mathcal{L}_{\mathrm{CL}}(x, x^{+}, N)
+ \max_{\|\delta\|_2 \le \epsilon} \mathcal{L}_{\mathrm{CL}}(x+\delta, x^{+}, N)\Big].
$$

**Why it regularises.** For small ε, a first-order expansion gives

$$
\max_{\|\delta\|_2 \le \epsilon} \mathcal{L}(x+\delta) \approx \mathcal{L}(x) + \epsilon\,\|\nabla_x \mathcal{L}(x)\|_2 ,
$$

so adversarial training is approximately the clean loss plus an input-gradient penalty: the first-order view of why the encoder is steered towards stable features.

**Multi-source encoder.** With *n* sources, source *i* has a projection h<sub>ψᵢ</sub> that maps its Nᵢ channels to a common width d<sub>h</sub>, followed by the shared encoder f<sub>θ</sub> that outputs *d* dimensions:

$$
F_i = f_{\theta} \circ h_{\psi_i}, \qquad
\min_{\theta, \{\psi_i\}} \frac{1}{n} \sum_{j=1}^{n} \mathbb{E}\Big[\mathcal{L}_{\mathrm{ACORN}}(x_j, x_j^{+}, N_j; F_j)\Big].
$$

A step on source *j* updates θ and ψⱼ only.

**Decoding losses.** The decoder g<sub>ω</sub> maps the embedding sequence to outputs. For language, with a CTC loss that marginalises over all alignments of the target *y* to the per-bin outputs,

$$
\mathcal{L}_{\mathrm{CTC}}(\hat{Y}, y) = -\log \sum_{\pi \in \mathcal{C}^{-1}(y)} \prod_{t=1}^{T} p_t(\pi_t),
$$

where 𝒞 collapses repeats and removes blanks. For motor tasks, the mean-squared error

$$
\mathcal{L}_{\mathrm{MSE}} = \frac{1}{T'} \sum_{t=1}^{T'} \big\|\hat{y}_t - y_t\big\|_2^2 .
$$

**Joint objective.** With a weight λ<sub>dec</sub> ≥ 0 on the decoding loss,

$$
\min_{\theta, \{\psi_i, \omega_i\}} \frac{1}{n} \sum_{i=1}^{n}
\Big( \mathbb{E}\,\mathcal{L}_{\mathrm{ACORN}}(x_i, x_i^{+}, N_i; F_i)
+ \lambda_{\mathrm{dec}}\, \mathbb{E}\,\mathcal{L}_{\mathrm{dec}}^{(i)} \Big).
$$

The frozen-encoder regime corresponds to λ<sub>dec</sub> = 0 while the encoder trains; the end-to-end regime keeps λ<sub>dec</sub> > 0.

**Inference.** For any sample of dataset *i* (training, seen-day or unseen-day), the prediction is $\hat{y} = g_{\omega_i}\big(f_\theta(h_{\psi_i}(x))\big)$ with all parameters fixed. The paper's supplement also contains a theoretical analysis.

::::

Next: [Robustness evaluation](robustness.md)
