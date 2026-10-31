# Get started

ACORN is a Python package for training neural decoders that keep working on new recording days ([Why ACORN](../concepts/why-acorn.md)). This section takes you from nothing to a first result.

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} 1. Installation
:link: installation
:link-type: doc

One `pip` command, plus notes for GPUs, Colab and development installs.
:::

:::{grid-item-card} 2. Quickstart
:link: quickstart
:link-type: doc

Your first result: train ACORN on macaque CO-M and read seen vs unseen R².
:::

:::{grid-item-card} 3. Pretrained models
:link: pretrained
:link-type: doc

Skip training. Load a published model with one line of Python.
:::
::::

## Which path is yours?

| You want to... | Go to |
|---|---|
| See ACORN working without installing anything | [Demo gallery](../demos/index.md): read a notebook with its outputs, or open one in Colab |
| Understand the idea before running code | [Concepts](../concepts/index.md) |
| Train on a paper dataset | [Quickstart](quickstart.md), then the [motor](../guides/motor-datasets.md) or [language](../guides/language-datasets.md) guide |
| Use your own recordings | [Bring your own data](../guides/bring-your-own-data.md) |
| Reproduce a figure or table from the paper | [Reproduce the paper](../reproduce.md) |

:::{tip}
Unfamiliar word? Terms such as seen day, unseen day, source and recipe are defined in the [glossary](../concepts/glossary.md).
:::

```{toctree}
:hidden:
:maxdepth: 1

installation
quickstart
pretrained
```
