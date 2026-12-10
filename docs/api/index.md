# API reference

The public Python surface of ACORN. Everything on this page is importable from `acorn` or one of its documented sub-modules; the bundled XDS code in `acorn/_vendor/` and the `cebra` dependency are not part of the API.

::::{grid} 1 1 2 3
:gutter: 3

:::{grid-item-card} Training
:link: training
:link-type: doc

`train_model`, the config classes, `TrainResult`, `load_pretrained`.
:::

:::{grid-item-card} Data
:link: data
:link-type: doc

Dataset specs and the registry.
:::

:::{grid-item-card} Recipes
:link: recipes
:link-type: doc

Register and look up model recipes.
:::

:::{grid-item-card} Evaluation
:link: evaluation
:link-type: doc

R², CER, robustness tests, consistency, language-model scores.
:::

:::{grid-item-card} Run files
:link: io
:link-type: doc

`save_run`, `load_run`, `load_checkpoint`.
:::

:::{grid-item-card} Language model
:link: language-model
:link-type: doc

Optional rescoring of language runs.
:::
::::

```{toctree}
:hidden:
:maxdepth: 1

training
data
recipes
evaluation
io
language-model
```
