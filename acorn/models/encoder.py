"""ACORN encoder: a shared convolutional trunk with per-source input layers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from acorn.models.offset36_multi import Offset10MultiEncoder, Offset36MultiEncoder

ENCODER_TRUNKS = {"offset36": Offset36MultiEncoder, "offset10": Offset10MultiEncoder}


class AcornEncoder(nn.Module):
    """ACORN encoder: a shared convolutional trunk with a per-source input layer (projection)
    and output layer, added via ``add_session``.

    Maps neural activity to embeddings of dimension ``embedding_dim`` (d = 64 in the paper).
    ``hidden_dim`` is the width of the shared convolutional trunk.
    """

    def __init__(self, hidden_dim: int = 256, embedding_dim: int = 64, trunk: str = "offset36"):
        super().__init__()
        if trunk not in ENCODER_TRUNKS:
            raise ValueError(f"Unknown trunk {trunk!r}; choose from {sorted(ENCODER_TRUNKS)}")
        self.embedding_dim = embedding_dim
        self.trunk = trunk
        self.session_keys: list[str] = []
        self.cebra = ENCODER_TRUNKS[trunk](hidden_dim, embedding_dim)

    @staticmethod
    def _safe_key(session_key: str) -> str:
        return f"ds_{session_key}"

    def add_session(self, session_key: str, num_neurons: int, use_smooth: bool = True):
        sk = self._safe_key(session_key)
        self.session_keys.append(session_key)
        self.cebra.add_session(sk, num_neurons, use_smooth=use_smooth)

    def encode(self, x: torch.Tensor, lengths: torch.Tensor, session_key: str):
        sk = self._safe_key(session_key)
        x = x.permute(0, 2, 1)
        offset = self.cebra.get_offset()
        x = F.pad(x, (offset.left, offset.right - 1), mode="replicate")
        x = self.cebra(x, sk)
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        x = x.permute(0, 2, 1)
        return x, lengths

    def encode_windows(self, x: torch.Tensor, session_key: str) -> torch.Tensor:
        """Encode contrastive windows of shape (B, neurons, receptive field) to (B, embedding_dim)."""
        sk = self._safe_key(session_key)
        out = self.cebra(x, sk)
        if out.dim() == 3:
            out = out.squeeze(-1)
        return out

    def transform(self, x: torch.Tensor, session_key: str) -> torch.Tensor:
        """Full-trajectory embeddings (T, embedding_dim)."""
        sk = self._safe_key(session_key)
        return self.cebra.transform(x, sk)

    def get_offset(self):
        return self.cebra.get_offset()
