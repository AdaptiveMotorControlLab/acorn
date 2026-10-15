"""Default GRU decoder: clean MSE window steps, no embedding perturbation."""

from acorn.models.decoder_base import BaseGRUDecoder


class GRUDecoder(BaseGRUDecoder):
    """GRU decoder of the ``offset36_gru`` recipe, trained on frozen embeddings.

    The shared training loop lives on :class:`BaseGRUDecoder`.
    """

    pass
