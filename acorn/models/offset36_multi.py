import torch
import torch.nn as nn
import torch.nn.functional as F

import acorn._vendor.cebra.models.layers as cebra_layers
from acorn._vendor import cebra
from acorn.models.augmentation import GaussianSmoothing
from acorn.utils.legacy import register_dataset_key_remap

SMOOTH_KERNEL = 20
SMOOTH_SIGMA = 2.0


class SessionInputLayer(nn.Module):
    """Per-source convolution: one ``Conv1d`` per dataset key.

    Used as the per-source input layer (projection) and the per-source output layer.
    """

    def __init__(self, num_units, kernel=2) -> None:
        super().__init__()
        self.num_units = num_units
        self.kernel = kernel
        self.session_dict = nn.ModuleDict()

    def add_session(self, session_name, num_neurons):
        self.session_dict.add_module(
            session_name, nn.Conv1d(num_neurons, self.num_units, self.kernel)
        )

    def forward(self, x, session_name):
        return self.session_dict[session_name](x)


class Offset36MultiEncoder(nn.Module):
    """Convolutional trunk with a 36-bin receptive field, shared across data sources.

    Each source adds its own input layer (:class:`SessionInputLayer`) and output layer.
    """

    def _make_layers(self, num_units, p, n):
        return [
            cebra_layers._Skip(
                torch.nn.Dropout1d(p=p), nn.Conv1d(num_units, num_units, 3), nn.GELU()
            )
            for _ in range(n)
        ]

    def __init__(self, num_units, num_outputs, normalize=True) -> None:
        super().__init__()
        self.num_units = num_units
        self.session_layer = SessionInputLayer(num_units, 2)
        net = [
            torch.nn.Dropout1d(p=0.1),
            nn.GELU(),
            *self._make_layers(num_units, 0.1, 16),
        ]
        self.first_net = nn.Sequential(*net)
        self.last_layer_multi = SessionInputLayer(num_outputs, 3)
        self.smoothers = nn.ModuleDict()
        tail: list = []
        if normalize:
            tail += (cebra_layers._Norm(),)
        tail += (cebra_layers.Squeeze(),)
        self.last_net = nn.Sequential(*tail)
        # Older checkpoints name per-dataset modules ``ds_<legacy key>`` (``ds_jango``).
        register_dataset_key_remap(self)

    def _apply_smoother(self, x, session):
        smoother = self.smoothers[session]
        if isinstance(smoother, nn.Identity):
            return x
        x = x.permute(0, 2, 1)
        x = smoother(x)
        return x.permute(0, 2, 1)

    def forward(self, x, session):
        x = self._apply_smoother(x, session)
        x = self.session_layer(x, session)
        x = self.first_net(x)
        x = self.last_layer_multi(x, session)
        x = self.last_net(x)
        return x

    def add_session(self, session_name, num_neurons, use_smooth=False):
        self.session_layer.add_session(session_name, num_neurons)
        self.last_layer_multi.add_session(session_name, self.num_units)
        if use_smooth:
            self.smoothers[session_name] = GaussianSmoothing(
                num_neurons, SMOOTH_KERNEL, SMOOTH_SIGMA, dim=1
            )
        else:
            self.smoothers[session_name] = nn.Identity()

    def get_offset(self):
        return cebra.data.Offset(18, 18)

    def transform(self, x, session):
        offset = self.get_offset()
        x = F.pad(x.unsqueeze(0), (0, 0, offset.left, offset.right - 1), mode="replicate").permute(
            0, 2, 1
        )
        x = self.forward(x, session).squeeze(0).permute(1, 0)
        return x
