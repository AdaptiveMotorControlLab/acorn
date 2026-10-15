# Language model

Optional rescoring of a language run, in memory or saved, with an n-gram and a neural language model. `train_model` never turns it on. It needs Docker, a lot of RAM and the decoding graphs; see the [Language datasets guide](../guides/language-datasets.md#language-model-rescoring-optional).

```{eval-rst}
.. autofunction:: acorn.lm.rescore_result

.. autofunction:: acorn.lm.rescore_export

.. autoexception:: acorn.lm.LmPrerequisiteError
```
