# Training

Public training entry points. `acorn.train_model` dispatches on the type of its config: a `TrainConfig` runs time-binned (motor) training, and a `SequenceTrainConfig` runs joint contrastive and CTC training (language). Neither writes files; see [Run files](io.md) to save a result. [How ACORN trains](../concepts/how-acorn-trains.md) explains each setting in plain language.

```{eval-rst}
.. autofunction:: acorn.train_model

.. autofunction:: acorn.load_pretrained

.. autoclass:: acorn.TrainConfig

.. autoclass:: acorn.SequenceTrainConfig

.. autoclass:: acorn.AdvConfig

.. autoclass:: acorn.TrainResult

.. autofunction:: acorn.set_seed
```
