---
html_theme.sidebar_secondary.remove: true
---

# Demos

The demos are Jupyter notebooks. Eight train ACORN end to end on real recordings (four also train CEBRA, ACORN with the adversarial term off, and compare the two; the two macaque demos compare ACORN with a Baseline instead, and the Perich and hippocampus ACORN-Multi demos train ACORN-Multi alone); the ninth, NLP21 with a language model, trains nothing and loads the released models. Every notebook is saved with its outputs, so you can read it on these pages without running it.

:::{admonition} Tuned to run fast
:class: tip

Most demos use fewer training steps, fewer sessions or smaller models than the paper, and one random seed instead of five, so that they finish quickly, many on a free Colab GPU. The exceptions: [the four-language-dataset demo](notebooks/demo_language_multi.ipynb) keeps the paper's model and training schedule and lightens only the evaluation (one seed, no language model), and the [language-model demo](notebooks/demo_nlp21_lm.ipynb) trains nothing. [The NLP21 demo](notebooks/demo_nlp21.ipynb) is light: 3,000 steps and a 2-layer GRU decoder, so that it trains on a free Colab GPU. For the paper's experiments at their full training schedule, use [Reproduce the paper](../reproduce.md), which maps each figure and table to its experiment id.
:::

Not every demo fits a free Colab session. Every notebook opens with a Requirements table (GPU, run time, download size): check it before you run one. CO-M, NLP21, Perich with one session and the two hippocampus demos say that a free Colab GPU is enough; the two ACORN-Multi motor demos need one GPU and are slower on a free one; the language-model demo trains nothing but needs Docker and about 64 GiB of RAM, so it runs only on your own machine and has no Colab link; the four-language-dataset demo needs a data-centre GPU for many hours. Unless you have that hardware, read the saved notebooks of those last two instead.

New to ACORN? Start with [ACORN on CO-M](notebooks/demo_macaque_com.ipynb) (motor) or [Handwriting decoding on NLP21](notebooks/demo_nlp21.ipynb) (language): both run on a free Colab GPU. The line at the bottom of each card repeats the notebook's own run time (an estimate where the notebook says so), its hardware and, for most, its download size; the Requirements table at the top of the notebook has the details.

## Motor decoding (paper datasets)

Decode hand movement and muscle activity from macaque motor cortex. The macaque demos test on days the model never saw, and the four-dataset demo then also under a PGD attack; the Perich demos, with one session per monkey, test under a PGD attack.

::::{grid} 1 1 2 2
:gutter: 3
:class-container: acorn-gallery

:::{grid-item-card} ACORN on CO-M
:img-top: ../_static/thumbs/demo_macaque_com.png
:img-alt: Preview of the ACORN on CO-M demo
:link: notebooks/demo_macaque_com
:link-type: doc
:class-card: acorn-demo-card

Train ACORN on the centre-out reaching dataset (monkey M) and compare it with a Baseline (trained without the adversarial term) on the seen day and the 10 unseen days (mean unseen R² 0.661 against −0.507), then look at the decoded reach trajectories.

{bdg-primary-line}`Motor` {bdg-secondary-line}`CO-M`

+++
~40 min on a free Colab GPU (L4, estimate) · about 0.7 GB download, Dryad credentials · [Colab](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_macaque_com.ipynb)
:::

:::{grid-item-card} ACORN-Multi on four macaque datasets
:img-top: ../_static/thumbs/demo_macaque_multi.png
:img-alt: Preview of the ACORN-Multi on four macaque datasets demo
:link: notebooks/demo_macaque_multi
:link-type: doc
:class-card: acorn-demo-card

One shared encoder trained jointly on CO-M, RT-M, IW-J and PG-P, compared with a Baseline on the seen and unseen days of each dataset and under a PGD attack.

{bdg-primary-line}`Motor` {bdg-secondary-line}`CO-M` {bdg-secondary-line}`RT-M` {bdg-secondary-line}`IW-J` {bdg-secondary-line}`PG-P`

+++
~30 min on a data-centre GPU, about 1 to 1.5 h on a Colab L4 (estimate) · 6 GB download, Dryad credentials · [Colab](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_macaque_multi.ipynb)
:::

:::{grid-item-card} Perich reaching, single-session ACORN
:img-top: ../_static/thumbs/demo_perich_single.png
:img-alt: Preview of the Perich reaching, single-session ACORN demo
:link: notebooks/demo_perich_single
:link-type: doc
:class-card: acorn-demo-card

ACORN against CEBRA on each of four Perich sessions (one per monkey), with a separate pair of models per session, under a strong PGD attack (ε = 1.0).

{bdg-primary-line}`Motor` {bdg-secondary-line}`Perich`

+++
~1.5 to 2 h on a free Colab GPU (L4, estimate) · 13 GB download · [Colab](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_perich_single.ipynb)
:::

:::{grid-item-card} Perich reaching, ACORN-Multi
:img-top: ../_static/thumbs/demo_perich_multi.png
:img-alt: Preview of the Perich reaching, ACORN-Multi demo
:link: notebooks/demo_perich_multi
:link-type: doc
:class-card: acorn-demo-card

ACORN-Multi on its own: one shared encoder over four Perich sessions, scored on each session on clean input, with Gaussian noise (σ = 0.75) and under a PGD attack (ε = 0.5).

{bdg-primary-line}`Motor` {bdg-secondary-line}`Perich`

+++
~15 min on a data-centre GPU, about 30 to 45 min on a Colab L4 (estimate) · 13 GB download · [Colab](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_perich_multi.ipynb)
:::

::::


## Language decoding (paper datasets)

Decode attempted handwriting and speech into text with CTC, with an optional language-model stage.

::::{grid} 1 1 2 3
:gutter: 3
:class-container: acorn-gallery

:::{grid-item-card} Handwriting decoding on NLP21
:img-top: ../_static/thumbs/demo_nlp21.png
:img-alt: Preview of the Handwriting decoding on NLP21 demo
:link: notebooks/demo_nlp21
:link-type: doc
:class-card: acorn-demo-card

Train ACORN and CEBRA on NLP21 with lighter models than the paper's (3,000 steps, one seed) and compare character error on seen and unseen days, before any language model (0.277 against 0.411 over all test sentences). Example sentences: the lowest CER.

{bdg-primary-line}`Language` {bdg-secondary-line}`NLP21`

+++
~1 to 2 h on a free Colab GPU (L4, estimate) · 3.6 GB download, Dryad credentials · [Colab](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_nlp21.ipynb)
:::

:::{grid-item-card} NLP21 with language-model rescoring
:img-top: ../_static/thumbs/demo_nlp21_lm.png
:img-alt: Preview of the NLP21 with language-model rescoring demo
:link: notebooks/demo_nlp21_lm
:link-type: doc
:class-card: acorn-demo-card

No training: load the released ACORN and CEBRA models, decode NLP21, and compare the error (CER and WER) before and after an n-gram and a neural language model. Example sentences: the first 20 of each group, sorted by WER.

{bdg-primary-line}`Language` {bdg-secondary-line}`NLP21` {bdg-secondary-line}`Language model`

+++
≈ 8 min on one RTX A5000, plus first-run downloads · NVIDIA GPU, Docker, 64 GiB RAM · local only, no Colab
:::

:::{grid-item-card} ACORN-Multi on four language datasets
:img-top: ../_static/thumbs/demo_language_multi.png
:img-alt: Preview of the ACORN-Multi on four language datasets demo
:link: notebooks/demo_language_multi
:link-type: doc
:class-card: acorn-demo-card

ACORN-Multi against CEBRA, trained jointly on NLP10, NLP21, Speech24 and Speech45 with the paper's model and training schedule. Example sentences: the lowest CER.

{bdg-primary-line}`Language` {bdg-secondary-line}`NLP10` {bdg-secondary-line}`NLP21` {bdg-secondary-line}`Speech24` {bdg-secondary-line}`Speech45`

+++
Many hours on a data-centre GPU · ~20 GB download, ~20 GB RAM · [Colab link, not for a free GPU](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_language_multi.ipynb)
:::

::::


## Beyond the paper

Supplementary demos on rat hippocampus, CEBRA's classic benchmark. These are not paper results.

::::{grid} 1 1 2 3
:gutter: 3
:class-container: acorn-gallery

:::{grid-item-card} Rat hippocampus, one rat
:img-top: ../_static/thumbs/demo_hippocampus_single.png
:img-alt: Preview of the Rat hippocampus, one rat demo
:link: notebooks/demo_hippocampus_single
:link-type: doc
:class-card: acorn-demo-card

ACORN against CEBRA on one rat's position decoding, under Gaussian noise (σ = 0.5) and a PGD attack (ε = 0.2).

{bdg-primary-line}`Beyond the paper` {bdg-secondary-line}`Hippocampus`

+++
~13 min on a data-centre GPU, about 25 to 40 min on a Colab L4 (extrapolated) · 10 MB download · [Colab](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_hippocampus_single.ipynb)
:::

:::{grid-item-card} Rat hippocampus, four rats
:img-top: ../_static/thumbs/demo_hippocampus_multi.png
:img-alt: Preview of the Rat hippocampus, four rats demo
:link: notebooks/demo_hippocampus_multi
:link-type: doc
:class-card: acorn-demo-card

One shared encoder for four rats, scored on each rat on clean input and under a PGD attack (ε = 0.2): decoded position and embeddings.

{bdg-primary-line}`Beyond the paper` {bdg-secondary-line}`Hippocampus`

+++
~40 min on a data-centre GPU (estimate), roughly 1.5 to 2 h on a Colab L4 (rough guess) · 43 MB download · [Colab](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_hippocampus_multi.ipynb)
:::

::::


```{toctree}
:hidden:
:maxdepth: 1
:caption: Motor

CO-M (macaque) <notebooks/demo_macaque_com>
Macaque, four datasets <notebooks/demo_macaque_multi>
Perich, per session <notebooks/demo_perich_single>
Perich, shared encoder <notebooks/demo_perich_multi>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Language

NLP21 handwriting <notebooks/demo_nlp21>
NLP21 + language model <notebooks/demo_nlp21_lm>
Language, four datasets <notebooks/demo_language_multi>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Beyond the paper

Hippocampus, one rat <notebooks/demo_hippocampus_single>
Hippocampus, four rats <notebooks/demo_hippocampus_multi>
```
