# Customize the model

ACORN is built from replaceable parts. This guide names them, shows which settings change which part, and explains how to register your own variant.

## The parts

| Part | Class | Role |
|---|---|---|
| Encoder | `AcornEncoder` | Maps a 36-bin window of neural activity to an embedding (d = 64) |
| Projection | `SessionInputLayer` | One input layer per dataset (source), so datasets with different neuron counts share one encoder |
| Decoder | `GRUDecoder` | A GRU that reads embeddings and outputs movement or muscle activity |
| Adversarial decoder | `AdversarialGRUDecoder` | The same decoder, trained against PGD attacks on its input embeddings. Selected with `decoder_adv="pgd"` |
| Random-noise decoder | `RandomNoiseGRUDecoder` | A decoder fitted on randomly perturbed embeddings instead of worst-case ones. Selected with `decoder_adv="oneshot"` |

[How ACORN trains](../concepts/how-acorn-trains.md) explains what each does and why.

## Recipes

A recipe is a named bundle of encoder container, decoder class and trainer, selected with `TrainConfig.recipe` or `SequenceTrainConfig.recipe`. These ship with ACORN:

| Recipe | For | What it does |
|---|---|---|
| `offset36_gru` | motor (time-binned) | The multi-session model with a GRU decoder. The default |
| `offset36_gru_ets` | motor (time-binned) | Same as `offset36_gru`, with encode-then-sample training |
| `offset36_cebra` | motor (time-binned), one dataset | Trains one dataset with sklearn-style `CEBRA.fit` (`acorn.train.cebra_ext.AcornCEBRA`, on the PyPI `cebra` package). It is not the multi-session recipe |
| `offset36_ctc` | language (sequence) | Joint contrastive and CTC training. The default for `SequenceTrainConfig` |
| `offset10_gru` | motor (time-binned) | Same as `offset36_gru`, with a 10-bin encoder |
| `offset10_ctc` | language (sequence) | Same as `offset36_ctc`, with a 10-bin encoder |

offset36 names the encoder's 36-bin receptive field. List what is registered:

```python
import acorn

acorn.list_recipes()
```

## Change the adversarial term

All the adversarial settings live in `AdvConfig`:

```python
adv = acorn.AdvConfig(
    enabled=True,       # False gives plain contrastive training (CEBRA)
    eps=0.5,            # radius of the l2 ball
    steps=10,           # PGD steps
    style="channel",    # shape of the ball
)
```

| `style` | The ball is... |
|---|---|
| `channel` | one per neuron, over the 36-bin window (norm over time). Used for the macaque and language datasets in the paper |
| `time_bin` | one per time bin, over neurons. Used for Perich in the paper |
| `global` | one per sample |
| `oneshot` | random noise on the ball instead of a PGD attack (the ACORN-RN control) |

Keep `eps` together with `style` when you report a setting, because the same radius means different things for different shapes. The older style names `bin` and `cluster_pgd` are still accepted and map to `channel` and `time_bin`.

## Register your own recipe

Most workflows can use `offset36_gru`. Register a recipe when you need different model behaviour:

```python
from acorn import RecipeSpec, register_recipe
from acorn.models.decoder import GRUDecoder
from acorn.models.multi_session import MultiSessionModel
from acorn.train.encoder_trainer import EncoderTrainer

register_recipe(
    RecipeSpec(
        name="your_recipe",
        display_name="Your recipe",
        multi_cls=MultiSessionModel,
        decoder_cls=GRUDecoder,
        encoder_trainer_cls=EncoderTrainer,
    )
)
```

`RecipeSpec` also takes the optional `multi_kwargs` and `decoder_kwargs` dictionaries, which are passed on to the model and decoder constructors. Select the recipe with `TrainConfig(dataset_keys=[...], recipe="your_recipe")`. To change decoding, extend `BaseGRUDecoder` (in `acorn.models.decoder_base`); to change the optimiser, scheduler or gradient clipping, override `build_optimizer`, `build_scheduler` or `clip_grad` of `EncoderTrainer`. Language recipes are registered with `register_sequence_recipe` and a `SequenceRecipeSpec` (fields `name`, `display_name`, `multi_cls` and `trainer_cls`), and selected with `SequenceTrainConfig.recipe`.

## Package layout

For contributors who want the map of the code. Training loops are in the guides, not here.

```mermaid
graph TD
    data["acorn/data<br/>registry, loaders, splits<br/>sequence/ language loaders"]
    models["acorn/models<br/>encoder, decoders, recipe registry<br/>sequence/ CTC head"]
    trainpkg["acorn/train<br/>configs, adversarial, encoder trainer<br/>sequence/ CTC trainer"]
    evalpkg["acorn/eval<br/>R2, decoder probe, robustness<br/>sequence/ CER and export"]
    utils["acorn/utils<br/>amp, constants, history"]
    runners["acorn/runners<br/>train_model dispatch"]

    trainpkg --> models
    trainpkg --> data
    trainpkg --> utils
    evalpkg --> models
    evalpkg --> data
    evalpkg --> utils
    runners --> data
    runners --> models
    runners --> trainpkg
    runners --> evalpkg
    runners --> utils
```

`acorn.train_model` dispatches on the config class (`TrainConfig` for time-binned labels, `SequenceTrainConfig` for sequences). The two runners never import each other. The bundled XDS code lives in `acorn/_vendor/` and is not documented here; CEBRA is the PyPI `cebra` package.
