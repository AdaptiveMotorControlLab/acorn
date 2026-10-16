# User guides

Task-oriented pages for when you know what you want to do. If a word is new, the [glossary](../concepts/glossary.md) defines it.

## Train and evaluate

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Motor datasets
:link: motor-datasets
:link-type: doc

Train on the four macaque datasets or the 111 Perich sessions, and read the seen and unseen scores.
:::

:::{grid-item-card} Language datasets
:link: language-datasets
:link-type: doc

Train handwriting and speech decoders, and add the optional language-model stage.
:::

:::{grid-item-card} Evaluation
:link: evaluation
:link-type: doc

Seen versus unseen days, plus the Gaussian-noise and PGD robustness tests.
:::

:::{grid-item-card} Reproduce the paper
:link: ../reproduce
:link-type: doc

One command per experiment, at its full schedule, with the id for every figure and table.
:::

:::{grid-item-card} Save and share runs
:link: save-and-share-runs
:link-type: doc

Write a run to disk, load it back and plot it, and publish a pretrained pack.
:::
::::

## Adapt ACORN

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Bring your own data
:link: bring-your-own-data
:link-type: doc

Register recordings from a new lab, subject or task.
:::

:::{grid-item-card} Customize the model
:link: customize-the-model
:link-type: doc

Recipes, adversarial styles, encoder and decoder classes, and how to add your own.
:::
::::

## Reference

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Data sources
:link: data-sources
:link-type: doc

Where each dataset is downloaded from (DANDI, Google Drive, Dryad, Figshare), the credentials it needs and the full key list.
:::
::::

```{toctree}
:hidden:
:maxdepth: 1

motor-datasets
language-datasets
evaluation
bring-your-own-data
customize-the-model
save-and-share-runs
data-sources
```
