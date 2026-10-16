"""GRU decoder trained with a 10-step L2 PGD attack on embedding windows (GRU-ADV)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import optim

from acorn.models.decoder_base import BaseGRUDecoder, _setup_seed, sample_embedding_windows
from acorn.utils.amp import amp_ctx
from acorn.utils.l2_attack import init_adv_noise, pgd_step
from acorn.utils.legacy import normalize_adv_style


class AdversarialGRUDecoder(BaseGRUDecoder):
    """Clean MSE step, then a PGD attack on the embedding window and a second update.

    Decoder windows are (batch, time, embedding), so the l2 geometry differs from the
    encoder's (batch, neurons, time) windows: ``adv_style="channel"`` (default) gives every
    time bin its own ball over the embedding axis (the encoder's ``time_bin`` shape), and
    ``"global"`` gives each window a single ball.
    """

    def __init__(
        self,
        *args,
        adv_eps: float = 0.1,
        adv_steps: int = 10,
        adv_style: str = "channel",
        final_adv_grad_clip: float | None = None,
        val_schedule: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.adv_eps = float(adv_eps)
        self.adv_steps = int(adv_steps)
        adv_style = normalize_adv_style(adv_style)
        if adv_style not in {"channel", "global"}:
            raise ValueError("adv_style must be 'channel' or 'global'")
        self.adv_style = adv_style
        self.final_adv_grad_clip = final_adv_grad_clip
        self.val_schedule = bool(val_schedule)
        self.adv_alpha = self.adv_eps * 2 / self.adv_steps

    def _pgd_step(self, x_adv, grad, x_clean):
        """One normalized-gradient step and l2 projection (``channel`` keeps the original arithmetic)."""
        if self.adv_style != "channel":
            return pgd_step(x_adv, grad, x_clean, self.adv_eps, self.adv_alpha, self.adv_style)
        with torch.no_grad():
            grad_norm = grad.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            x_adv = (x_adv + self.adv_alpha * (grad / grad_norm)).detach()
            delta = x_adv - x_clean
            delta_norm = delta.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            scale = torch.clamp(self.adv_eps / delta_norm, max=1.0)
            return (x_clean + delta * scale).detach()

    def fit(self, train_x: torch.Tensor, train_y: torch.Tensor, seed: int = 42, **kwargs):
        """Train for half the step budget, or with the shared validation / retrain fit if ``val_schedule``."""
        if self.val_schedule:
            return super().fit(train_x, train_y, seed=seed, **kwargs)
        n_train_steps = kwargs.get("n_train_steps", self.n_train_steps) // 2
        device = self.device or train_x.device
        self.to(device)
        _setup_seed(seed)
        train_x = train_x.to(device).float()
        train_y = train_y.to(device).float()
        mse_fn = nn.MSELoss()
        self._fit_fixed_steps(train_x, train_y, device, mse_fn, n_steps=n_train_steps)
        return self

    def _train_window_step(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        window_size: int,
        device: torch.device,
        optimizer: optim.Optimizer,
        mse_fn: nn.Module,
    ) -> torch.Tensor | None:
        self.train()
        x_batch, y_batch, lengths = sample_embedding_windows(
            train_x, train_y, self.batch_size, window_size, device
        )
        with amp_ctx(device):
            pred = self.forward(x_batch, lengths)
            loss = mse_fn(pred, y_batch)
        if not torch.isfinite(loss):
            return None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()

        x_clean = x_batch.detach().clone()
        x_adv = init_adv_noise(x_clean, self.adv_eps, self.adv_style, device)

        for _ in range(self.adv_steps):
            x_adv.requires_grad_(True)
            with amp_ctx(device):
                pred = self.forward(x_adv, lengths)
                adv_loss = mse_fn(pred, y_batch)
            (grad,) = torch.autograd.grad(adv_loss, x_adv, only_inputs=True)
            x_adv = self._pgd_step(x_adv, grad, x_clean)

        with amp_ctx(device):
            pred = self.forward(x_adv, lengths)
            adv_loss = mse_fn(pred, y_batch)
        optimizer.zero_grad(set_to_none=True)
        if torch.isfinite(adv_loss):
            adv_loss.backward()
            if self.final_adv_grad_clip is not None:
                nn.utils.clip_grad_norm_(self.parameters(), self.final_adv_grad_clip)
            optimizer.step()
        return loss
