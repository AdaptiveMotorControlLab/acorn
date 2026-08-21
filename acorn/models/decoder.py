"""Default (mgd8) GRU decoder: clean MSE window steps, no embedding PGD."""

from acorn.models.decoder_base import BaseGRUDecoder


class MonkeyDecoder(BaseGRUDecoder):
    """mgd8 recipe decoder. Shared loop lives on :class:`BaseGRUDecoder`."""

    pass
