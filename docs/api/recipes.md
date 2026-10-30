# Recipes

A recipe is an encoder container, a decoder class and a trainer class registered under a name. The built-in recipes are `offset36_gru`, `offset36_gru_ets`, `offset36_cebra` and `offset36_ctc`. See [Customize the model](../guides/customize-the-model.md).

```{eval-rst}
.. autofunction:: acorn.list_recipes

.. autofunction:: acorn.get_recipe

.. autofunction:: acorn.get_sequence_recipe

.. autofunction:: acorn.register_recipe

.. autofunction:: acorn.register_sequence_recipe

.. autoclass:: acorn.RecipeSpec

.. autoclass:: acorn.SequenceRecipeSpec
```
