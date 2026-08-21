"""Training: adversarial PGD, CEBRA contrastive, encoder trainers.

``TrainConfig`` / CLI live in :mod:`acorn.train.config` and are re-exported
from the top-level :mod:`acorn` package. This package init deliberately
does not import ``config`` so that :mod:`acorn.models.registry` can import
trainer classes without a circular import.
"""

from acorn.train.encoder_trainer import EncoderTrainer, train_encoder_phase

__all__ = [
    "EncoderTrainer",
    "train_encoder_phase",
]
