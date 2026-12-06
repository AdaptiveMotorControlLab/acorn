"""Single-dataset sklearn CEBRA.fit adapter satisfying EncoderModel."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from acorn.models.multi_session import SessionDecoderView, SessionEncoderView

ARCHITECTURE = "offset36-model-more-dropout"
_EXTRA_STATE = "_extra_state"
_ENCODER_PREFIX = "encoder_net."


class CebraFitModel(nn.Module):
    """Wraps a fitted sklearn ``CEBRA`` estimator as an ``EncoderModel``.

    The estimator's torch network is registered as the submodule ``encoder_net``, so
    ``state_dict()`` holds its weights. The hyperparameters that rebuild it travel in the
    state dict's ``_extra_state`` entry; :meth:`load_state_dict` uses them to restore a
    trained network into a fresh model without refitting.
    """

    def __init__(self, hidden_dim: int = 256, embedding_dim: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.estimator = None
        self.encoder_net: nn.Module | None = None
        self._session_key: str | None = None
        self._n_neurons: int | None = None
        self._n_labels: dict[str, int] = {}
        self._session_decoders: dict = {}
        self._offset = None

    def add_session(
        self, session_key: str, num_neurons: int, n_labels: int, use_smooth: bool = True
    ) -> None:
        if self._session_key is not None and session_key != self._session_key:
            raise ValueError("offset36_cebra trains a single session.")
        self._session_key = session_key
        self._n_neurons = num_neurons
        self._n_labels[session_key] = n_labels

    def attach_estimator(self, estimator) -> None:
        self.estimator = estimator
        self.encoder_net = getattr(estimator, "model_", None)
        self._offset = getattr(estimator, "offset_", None)

    def get_extra_state(self) -> dict | None:
        """Hyperparameters that rebuild the CEBRA network; stored beside its weights."""
        est = self.estimator
        offset = self.get_offset()
        if est is None or self.encoder_net is None or offset is None:
            return None
        return {
            "model_architecture": est.model_architecture,
            "num_hidden_units": int(est.num_hidden_units),
            "output_dimension": int(est.output_dimension),
            "num_neurons": int(est.n_features_in_),
            "offset": [int(offset.left), int(offset.right)],
        }

    def set_extra_state(self, state) -> None:
        """No-op: :meth:`load_state_dict` reads the entry and builds the network first."""

    def _build_estimator(self, spec: dict) -> None:
        """Attach a fitted-looking CEBRA estimator around a freshly initialised network."""
        import cebra

        net = cebra.models.init(
            spec["model_architecture"],
            num_neurons=spec["num_neurons"],
            num_units=spec["num_hidden_units"],
            num_output=spec["output_dimension"],
        )
        offset = net.get_offset()
        if "offset" in spec and [offset.left, offset.right] != list(spec["offset"]):
            raise ValueError(
                f"Saved offset {list(spec['offset'])} does not match the rebuilt "
                f"{spec['model_architecture']!r} network ({[offset.left, offset.right]})."
            )
        estimator = cebra.CEBRA(
            model_architecture=spec["model_architecture"],
            num_hidden_units=spec["num_hidden_units"],
            output_dimension=spec["output_dimension"],
            device="cpu",
        )
        # The attributes sklearn ``fit`` sets and ``transform`` reads.
        estimator.model_ = net
        estimator.offset_ = offset
        estimator.n_features_ = estimator.n_features_in_ = spec["num_neurons"]
        estimator.num_sessions_ = None
        estimator.device_ = "cpu"
        # CEBRA >= 0.6 runs ``transform`` through the solver; give it a fitted one.
        solver = cebra.solver.init(
            "single-session", model=net, criterion=None, optimizer=None, tqdm_on=False
        )
        solver.n_features = spec["num_neurons"]
        estimator.solver_ = solver
        estimator.solver_name_ = "single-session"
        self.attach_estimator(estimator)

    def load_state_dict(self, state_dict, strict=True):
        if not any(key.startswith(_ENCODER_PREFIX) for key in state_dict):
            raise ValueError(
                "This checkpoint has no CEBRA encoder weights: it was saved before "
                "offset36_cebra runs stored them. Retrain the run and save it again."
            )
        spec = state_dict.get(_EXTRA_STATE)
        if spec is None:
            # Tensors-only state (e.g. a pretrained pack): use this model's own sizes.
            if self._n_neurons is None:
                raise ValueError(
                    "Call add_session(...) before loading weights without saved sizes."
                )
            spec = {
                "model_architecture": ARCHITECTURE,
                "num_hidden_units": self.hidden_dim,
                "output_dimension": self.embedding_dim,
                "num_neurons": self._n_neurons,
            }
            state_dict = {**state_dict, _EXTRA_STATE: spec}
        if self.estimator is None:
            self._build_estimator(spec)
        return super().load_state_dict(state_dict, strict)

    def _as_numpy(self, x):
        if hasattr(x, "detach"):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def encode(self, x: torch.Tensor, lengths: torch.Tensor, session_key: str):
        embs = []
        out_lens = []
        for i in range(x.shape[0]):
            t = int(lengths[i].item()) if lengths is not None else x.shape[1]
            emb = self.transform(x[i, :t], session_key)
            embs.append(emb)
            out_lens.append(emb.shape[0])
        max_t = max(out_lens)
        padded = x.new_zeros(x.shape[0], max_t, self.embedding_dim)
        for i, emb in enumerate(embs):
            padded[i, : emb.shape[0]] = emb.to(padded.device)
        return padded, torch.tensor(out_lens, device=x.device, dtype=torch.long)

    def encode_windows(self, x: torch.Tensor, session_key: str) -> torch.Tensor:
        if self.estimator is None or not hasattr(self.estimator, "model_"):
            raise RuntimeError("sklearn CEBRA estimator is not fitted.")
        out = self.estimator.model_(x)
        if out.dim() == 3:
            out = out.squeeze(-1)
        return out

    def _transform_keep_grad(self, x: torch.Tensor) -> torch.Tensor:
        """Pad like sklearn ``CEBRA.transform``, then call ``model_`` without ``no_grad``.

        sklearn ``transform`` always numpy-copies under ``torch.no_grad``, which
        breaks eval-time L2 attacks (``l2_attack_eval``).
        """
        model = getattr(self.estimator, "model_", None)
        if model is None:
            raise RuntimeError("sklearn CEBRA estimator is not fitted.")
        offset = self.get_offset()
        if offset is None:
            raise RuntimeError("sklearn CEBRA estimator has no offset_.")
        # x: (T, neurons) -> (1, neurons, T), edge-pad time like np.pad mode="edge".
        x_in = x.transpose(0, 1).unsqueeze(0)
        x_in = F.pad(x_in, (int(offset.left), int(offset.right) - 1), mode="replicate")
        out = model(x_in)
        if out.dim() == 3:
            out = out.squeeze(0).transpose(0, 1)
        return out

    def transform(self, x: torch.Tensor, session_key: str) -> torch.Tensor:
        if self.estimator is None:
            raise RuntimeError("sklearn CEBRA estimator is not fitted.")
        if isinstance(x, torch.Tensor) and x.requires_grad:
            return self._transform_keep_grad(x)
        device = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
        arr = self._as_numpy(x)
        out = self.estimator.transform(arr)
        return torch.as_tensor(out, device=device, dtype=torch.float32)

    def get_offset(self):
        if self._offset is not None:
            return self._offset
        if self.estimator is not None and hasattr(self.estimator, "offset_"):
            return self.estimator.offset_
        return None

    def set_session_decoder(self, session_key: str, decoder) -> None:
        self._session_decoders[session_key] = decoder

    def session_decoder(self, session_key: str):
        if session_key in self._session_decoders:
            return self._session_decoders[session_key]
        return SessionDecoderView(self, session_key)

    def session_encoder(self, session_key: str):
        return SessionEncoderView(self, session_key)

    def encoder_parameters(self):
        if self.estimator is not None and hasattr(self.estimator, "model_"):
            yield from self.estimator.model_.parameters()

    def freeze_decoder(self) -> None:
        for decoder in self._session_decoders.values():
            for p in decoder.parameters():
                p.requires_grad_(False)

    def unfreeze_encoder(self) -> None:
        for p in self.encoder_parameters():
            p.requires_grad_(True)

    def encoder_train(self, mode: bool = True) -> None:
        if self.estimator is not None and hasattr(self.estimator, "model_"):
            self.estimator.model_.train(mode)

    def decoder_train(self, mode: bool = True) -> None:
        for decoder in self._session_decoders.values():
            decoder.train(mode)

    def to(self, device):
        super().to(device)
        if self.estimator is not None and hasattr(self.estimator, "to"):
            try:
                self.estimator.to(device)
            except Exception:
                pass
        return self

    def train(self, mode: bool = True):
        # The network keeps the mode set by encoder_train()/eval(): sklearn CEBRA transforms
        # in eval mode, so train(True) must not switch its dropout on.
        self.training = mode
        return self

    def eval(self, *args, **kwargs):
        super().eval()
        if self.estimator is not None and hasattr(self.estimator, "model_"):
            self.estimator.model_.eval()
        return self
