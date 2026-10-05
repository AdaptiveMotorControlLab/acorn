# Add a recipe

Time-bin recipes are registered in
[`acorn/models/registry.py`](/acorn/models/registry.py). A `RecipeSpec` selects
an encoder container, decoder, and encoder trainer.

Most time-bin workflows can use the existing `offset36_gru` recipe. Add a
recipe when it needs different model behavior:

```python
from acorn.models.decoder import MonkeyDecoder
from acorn.models.multi_session import MultiSessionModel
from acorn.models.registry import RecipeSpec, register_recipe
from acorn.train.encoder_trainer import EncoderTrainer

register_recipe(
    RecipeSpec(
        name="your_recipe",
        display_name="Your time-bin recipe",
        multi_cls=MultiSessionModel,
        decoder_cls=MonkeyDecoder,
        encoder_trainer_cls=EncoderTrainer,
    )
)
```

Select it with `TrainConfig(dataset_keys=[...], recipe="your_recipe")`.
Implement new decoder behavior by extending `BaseGRUDecoder`; implement new
optimizer, scheduler, or clipping behavior with `EncoderTrainer` hooks.

Sequence-format recipes use `register_sequence_recipe` and
`SequenceTrainConfig.recipe`. See [Add a sequence dataset](add-a-sequence-dataset.md).

Next: [Architecture](architecture.md)
