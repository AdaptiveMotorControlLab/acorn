"""ACORN encoder: a shared ``Offset36MultiEncoder`` trunk with per-source input layers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from acorn.models.offset36_multi import Offset36MultiEncoder


class AcornEncoder(nn.Module):
    """ACORN encoder: a shared ``Offset36MultiEncoder`` (36-bin receptive field) with a per-source
    input layer (projection) and output layer, added via ``add_session``.

    Maps neural activity to embeddings of dimension ``embedding_dim`` (d = 64 in the paper).
    ``hidden_dim`` is the width of the shared convolutional trunk.
    """

    def __init__(self, hidden_dim: int = 256, embedding_dim: int = 64):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.session_keys: list[str] = []
        self.cebra = Offset36MultiEncoder(hidden_dim, embedding_dim)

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
        x = F.pad(x, (18, 17), mode="replicate")
        x = self.cebra(x, sk)
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        x = x.permute(0, 2, 1)
        return x, lengths

    def encode_windows(self, x: torch.Tensor, session_key: str) -> torch.Tensor:
        """Encode contrastive windows of shape (B, neurons, 36) to (B, embedding_dim)."""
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
