# Concepts

This section explains the ideas behind ACORN (the problem it solves, how it is evaluated, how it trains, and how to read its results) without asking you to run anything.

ACORN is the code release of the paper *Robust neural embeddings enable recalibration-free neural decoders* (preprint, 2026). The pages here follow the paper's vocabulary, so that what you read in the docs, in the notebooks, and in the paper means the same thing.

## A reading path

If you are new, read the first three pages in order. They take about fifteen minutes and are enough to follow every demo notebook.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} 1. Why ACORN
:link: why-acorn
:link-type: doc

The recalibration problem, and what "recalibration-free" decoding means.
:::

:::{grid-item-card} 2. Seen and unseen days
:link: seen-and-unseen-days
:link-type: doc

The evaluation protocol, and why the unseen-day number is the one that matters.
:::

:::{grid-item-card} 3. How ACORN trains
:link: how-acorn-trains
:link-type: doc

Contrastive learning, the adversarial min-max objective, the encoder, the decoders, and the config fields that control each.
:::

:::{grid-item-card} 4. Robustness evaluation
:link: robustness
:link-type: doc

The two stress tests (Gaussian noise and a PGD attack) and how to read them.
:::

:::{grid-item-card} 5. Language decoding
:link: language-decoding
:link-type: doc

CTC decoding of characters and phonemes, CER, PER and WER, and the optional language-model stage.
:::

:::{grid-item-card} 6. Glossary
:link: glossary
:link-type: doc

Every term a new user meets, in alphabetical order.
:::
::::

:::{tip}
Looking for a definition? Keep the [glossary](glossary.md) open in a second tab. Terms such as *source*, *recipe*, *seen day* and *pre-LM* are used throughout the docs and the demos.
:::

## Which page do I need?

| I want to... | Read |
|---|---|
| Understand why zero-shot decoding is worth the effort | [Why ACORN](why-acorn.md) |
| Know what "seen" and "unseen" mean in a figure or a table | [Seen and unseen days](seen-and-unseen-days.md) |
| Change a hyperparameter and know what it does | [How ACORN trains](how-acorn-trains.md) |
| Check that a decoder survives noise or an attack | [Robustness evaluation](robustness.md) |
| Decode handwriting or speech into text, with or without a language model | [Language decoding](language-decoding.md) |

When you are ready to run code, go to [Get started](../start/quickstart.md) or browse the [demos](../demos/index.md).

```{toctree}
:maxdepth: 1
:hidden:

why-acorn
seen-and-unseen-days
how-acorn-trains
robustness
language-decoding
glossary
```

Next: [Why ACORN](why-acorn.md)
