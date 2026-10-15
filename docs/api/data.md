# Data

The dataset registry. `acorn.list_datasets()` returns the sorted keys of every trainable dataset, both motor and language. Keys are normalised (`"IW-J"` and `"iw_j"` are the same). Where each dataset comes from: [Data sources](../guides/data-sources.md).

```{eval-rst}
.. autofunction:: acorn.list_datasets

.. autofunction:: acorn.get_dataset

.. autofunction:: acorn.get_sequence_dataset

.. autoclass:: acorn.DatasetSpec

.. autoclass:: acorn.SequenceDatasetSpec
```
