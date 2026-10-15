"""Shape / offset smoke tests for encoder and decoder (CPU, tiny dims)."""

import torch

from acorn.models.encoder import AcornEncoder
from acorn.models.multi_session import MultiSessionModel


def test_encoder_offset_is_18_18():
    enc = AcornEncoder(hidden_dim=32, embedding_dim=8)
    enc.add_session("iw_j", num_neurons=16, use_smooth=False)
    off = enc.get_offset()
    assert off.left == 18 and off.right == 18


def test_multi_session_add_and_transform():
    model = MultiSessionModel(hidden_dim=32, embedding_dim=8)
    model.add_session("iw_j", num_neurons=16, n_labels=2, use_smooth=False)
    x = torch.randn(40, 16)
    out = model.transform(x, "iw_j")
    assert out.shape == (40, 8)
