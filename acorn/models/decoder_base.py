"""Neutral GRU decoder: sampling, fit loop, score, forward.

Owned by no recipe. Recipe classes subclass this and override
``_train_window_step`` when they need a different per-window update.
"""

from __future__ import annotations

import copy
import random
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from torch import optim

from acorn.log import get_logger, trange
from acorn.utils.amp import amp_ctx
from acorn.utils.l2_attack import fixed_radius_l2_noise
from acorn.utils.validation import VAL_FRAC, early_stop_schedule, split_time_aware

DEC_WINDOW_SIZE = 256
logger = get_logger(__name__)
DEC_BATCH_SIZE = 32
DEC_LR = 1e-3
DEC_L2_DECAY = 1e-5
DEC_RANDOM_L2_NOISE_EPS = 0.1


def _decoder_precision_context(device, amp_enabled: bool):
    """Autocast context for the decoder alone; ``amp_enabled=False`` forces fp32."""
    device = torch.device(device)
    if amp_enabled:
        return amp_ctx(device)
    if device.type in {"cuda", "cpu"}:
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _setup_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_embedding_windows(x, y, batch_size, window_size, device):
    t = int(x.shape[0])
    window_size = min(int(window_size), t)
    max_start = max(1, t - window_size + 1)
    starts = torch.randint(0, max_start, (batch_size,))
    idx = starts.unsqueeze(1) + torch.arange(window_size)
    if idx.device != x.device:
        idx = idx.to(x.device)
    x_batch = x[idx].to(device)
    y_batch = y[idx].to(device)
    lengths = torch.full((batch_size,), window_size, device=device, dtype=torch.long)
    return x_batch, y_batch, lengths


def _nonoverlapping_window_index(length: int, window_size: int, device) -> torch.Tensor | None:
    last = length - window_size + 1
    if last <= 0:
        return None
    starts = torch.arange(0, last, window_size, device=device)
    if starts.numel() == 0:
        return None
    return starts.unsqueeze(1) + torch.arange(window_size, device=device)


def _lengths_need_pack(lengths: torch.Tensor | None, seq_len: int) -> bool:
    if lengths is None:
        return False
    return bool((lengths != seq_len).any().item())


class BaseGRUDecoder(nn.Module):
    def __init__(
        self,
        embedding_dim=64,
        hidden=512,
        layers=2,
        dropout=0.4,
        bidir=False,
        n_labels=2,
        use_gru=True,
        n_train_steps=10_000,
        batch_size=DEC_BATCH_SIZE,
        window_size=DEC_WINDOW_SIZE,
        lr=DEC_LR,
        weight_decay=DEC_L2_DECAY,
        min_epochs=None,
        patience=None,
        kb_score_every=50,
        val_frac=VAL_FRAC,
        device=None,
        random_l2_noise=False,
        amp_enabled=True,
        score_window_batch_size=None,
        force_packing=False,
    ):
        super().__init__()
        self.use_gru = use_gru
        self.n_train_steps = n_train_steps
        self.batch_size = batch_size
        self.window_size = window_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.min_epochs = min_epochs
        self.patience = patience
        self.kb_score_every = max(1, int(kb_score_every))
        self.val_frac = val_frac
        self.device = device
        self.random_l2_noise = bool(random_l2_noise)
        self.amp_enabled = bool(amp_enabled)
        if score_window_batch_size is not None:
            score_window_batch_size = int(score_window_batch_size)
            if score_window_batch_size < 1:
                raise ValueError("score_window_batch_size must be positive or None")
        self.score_window_batch_size = score_window_batch_size
        self.force_packing = bool(force_packing)
        self.best_epoch_ = 0
        self.best_val_r2_ = float("nan")
        if use_gru:
            self.gru = nn.GRU(
                embedding_dim,
                hidden,
                layers,
                batch_first=True,
                bidirectional=bidir,
                dropout=dropout if layers > 1 else 0.0,
            )
            self.linear = nn.Linear(hidden * (2 if bidir else 1), n_labels)
        else:
            self.gru = None
            self.linear = nn.Linear(embedding_dim, n_labels)

    def forward(self, embs: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if not self.amp_enabled:
            with _decoder_precision_context(embs.device, False):
                return self._forward_impl(embs.float(), lengths)
        return self._forward_impl(embs, lengths)

    def _forward_impl(
        self, embs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        if not self.use_gru:
            return self.linear(embs)
        if lengths is not None and (
            self.force_packing or _lengths_need_pack(lengths, embs.shape[1])
        ):
            packed = nn.utils.rnn.pack_padded_sequence(
                embs,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            out_packed, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        else:
            out, _ = self.gru(embs)
        return self.linear(out)

    @staticmethod
    def _split_time_aware(x: torch.Tensor, y: torch.Tensor, frac: float = VAL_FRAC):
        return split_time_aware(x, y, frac)

    def _fit_fixed_steps(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        device: torch.device,
        mse_fn: nn.Module,
        n_steps: int | None = None,
    ):
        """Train for a fixed number of steps with cosine LR schedule."""
        if n_steps is None:
            n_steps = self.n_train_steps
        window_size = min(self.window_size, train_x.shape[0])
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(n_steps, 1), eta_min=1e-5
        )
        for _ in trange(n_steps, desc="[Dec]", leave=False):
            self._train_window_step(train_x, train_y, window_size, device, optimizer, mse_fn)
            scheduler.step()
        self.best_epoch_ = n_steps
        self.best_val_r2_ = float("nan")

    def _early_stop_schedule(self, n_steps: int) -> tuple[int, int]:
        if self.min_epochs is not None and self.patience is not None:
            return self.min_epochs, self.patience
        rel_min, rel_pat = early_stop_schedule(n_steps)
        return (
            self.min_epochs if self.min_epochs is not None else rel_min,
            self.patience if self.patience is not None else rel_pat,
        )

    def _score_at(self, n_steps: int) -> int:
        """Score at most every ``kb_score_every`` epochs"""
        if n_steps < 2 * self.kb_score_every:
            return 1
        return self.kb_score_every

    def _fit_keep_best(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        device: torch.device,
        mse_fn: nn.Module,
        n_steps: int,
    ) -> None:
        """Train on the full split, score the same split, restore best weights."""
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        min_epochs, patience = self._early_stop_schedule(n_steps)
        score_at = self._score_at(n_steps)
        best_epoch, best_r2, bad = 0, -1e9, 0
        best_state = copy.deepcopy(self.state_dict())
        window_size = min(self.window_size, train_x.shape[0])
        progress = trange(n_steps, desc="[DecKeepBest]", leave=False)
        for epoch in progress:
            self._train_window_step(train_x, train_y, window_size, device, optimizer, mse_fn)
            if (epoch + 1) % score_at != 0 and epoch != n_steps - 1:
                continue
            self.eval()
            r2 = self.score(train_x, train_y, device)
            if r2 > best_r2:
                best_r2 = r2
                best_epoch = epoch + 1
                bad = 0
                best_state = copy.deepcopy(self.state_dict())
            else:
                if epoch >= min_epochs - patience:
                    bad += 1
                if bad >= patience:
                    logger.info(
                        "[DecKeepBest] epoch=%s/%s, best_epoch=%s, train_r2=%.3f",
                        epoch + 1,
                        n_steps,
                        best_epoch,
                        best_r2,
                    )
                    break
            progress.set_postfix(r2=f"{r2:.3f}", best=f"{best_r2:.3f}", refresh=False)
            logger.info(
                "[DecKeepBest] epoch=%s/%s r2=%.3f best_epoch=%s best_r2=%.3f",
                epoch + 1,
                n_steps,
                r2,
                best_epoch,
                best_r2,
            )
        self.load_state_dict(best_state)
        self.best_epoch_ = best_epoch if best_epoch else 1
        self.best_val_r2_ = best_r2 if best_r2 > -1e9 else float("nan")

    def fit(self, train_x: torch.Tensor, train_y: torch.Tensor, seed: int = 42, **kwargs):
        use_val_checkpoint = kwargs.get("use_val_checkpoint", True)
        n_train_steps = kwargs.get("n_train_steps", self.n_train_steps)
        device = self.device or train_x.device
        self.to(device)
        logger.info(
            "Fitting GRUDecoder on embeddings %s -> labels %s",
            tuple(train_x.shape),
            tuple(train_y.shape),
        )
        _setup_seed(seed)
        train_x = train_x.to(device).float()
        train_y = train_y.to(device).float()
        mse_fn = nn.MSELoss()
        keep_best = bool(kwargs.get("keep_best", False))

        if keep_best:
            self._fit_keep_best(train_x, train_y, device, mse_fn, n_train_steps)
            return self

        if not use_val_checkpoint:
            self._fit_fixed_steps(train_x, train_y, device, mse_fn, n_steps=n_train_steps)
            return self

        # Save initial weights so phase 2 can retrain from scratch on full data.
        init_state = copy.deepcopy(self.state_dict())

        # Phase 1: search on train split, monitor val to find best_epoch.
        tr_x, tr_y, val_x, val_y = self._split_time_aware(train_x, train_y, self.val_frac)
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_epoch, best_r2, bad = 0, -1e9, 0
        min_epochs, patience = self._early_stop_schedule(n_train_steps)
        score_at = self._score_at(n_train_steps)

        tr_window = min(self.window_size, tr_x.shape[0])
        progress = trange(n_train_steps, desc="[DecVal]", leave=False)
        for epoch in progress:
            self._train_window_step(tr_x, tr_y, tr_window, device, optimizer, mse_fn)
            if (epoch + 1) % score_at != 0 and epoch != n_train_steps - 1:
                continue
            self.eval()
            r2 = self.score(val_x, val_y, device)
            if r2 > best_r2:
                best_r2 = r2
                best_epoch = epoch + 1
                bad = 0
            else:
                if epoch >= min_epochs - patience:
                    bad += 1
                if bad >= patience:
                    logger.info(
                        "[EarlyStop] epoch=%s/%s, best_epoch=%s, best_r2=%.3f",
                        epoch + 1,
                        n_train_steps,
                        best_epoch,
                        best_r2,
                    )
                    break
            progress.set_postfix(r2=f"{r2:.3f}", best=f"{best_r2:.3f}", refresh=False)
            logger.info(
                "[DecVal] epoch=%s/%s r2=%.3f best_epoch=%s best_r2=%.3f",
                epoch + 1,
                n_train_steps,
                r2,
                best_epoch,
                best_r2,
            )

        if best_epoch == 0:
            best_epoch = 1

        logger.info(
            "[Retrain] best_epoch=%s, val_r2=%.3f → retraining on full data",
            best_epoch,
            best_r2,
        )

        # Phase 2: reset to initial weights, train on full data for best_epoch steps.
        self.load_state_dict(init_state)
        _setup_seed(seed)
        self._fit_fixed_steps(train_x, train_y, device, mse_fn, n_steps=best_epoch)

        self.best_epoch_ = best_epoch
        self.best_val_r2_ = best_r2 if best_r2 > -1e9 else float("nan")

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
        x_in = x_batch
        if self.random_l2_noise:
            x_in = x_batch + fixed_radius_l2_noise(x_batch, DEC_RANDOM_L2_NOISE_EPS, "global")
        with _decoder_precision_context(device, self.amp_enabled):
            pred = self.forward(x_in, lengths)
            loss = mse_fn(pred, y_batch)
        if not torch.isfinite(loss):
            return None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
        return loss

    def _window_lengths(self, window_x: torch.Tensor, window_size: int) -> torch.Tensor | None:
        """Full-length ``lengths`` for scoring windows when packing is forced, else None."""
        if not self.force_packing:
            return None
        return torch.full(
            (window_x.shape[0],), window_size, device=window_x.device, dtype=torch.long
        )

    def score(self, test_x, test_y, device) -> float:
        self.eval()
        test_x = test_x.float().to(device)
        test_y = test_y.float().to(device)
        window_size = min(self.window_size, test_x.shape[0])
        idx = _nonoverlapping_window_index(test_x.shape[0], window_size, test_x.device)
        if idx is None:
            return float("nan")
        window_batch_size = self.score_window_batch_size or int(idx.shape[0])
        pred_chunks = []
        label_chunks = []
        with torch.no_grad(), _decoder_precision_context(device, self.amp_enabled):
            for start in range(0, int(idx.shape[0]), window_batch_size):
                batch_idx = idx[start : start + window_batch_size]
                window_x = test_x[batch_idx]
                lengths = self._window_lengths(window_x, window_size)
                pred_chunks.append(self.forward(window_x, lengths))
                label_chunks.append(test_y[batch_idx])
        preds = (
            torch.cat(pred_chunks, dim=0)
            .reshape(-1, self.linear.out_features)
            .float()
            .cpu()
            .numpy()
        )
        labels_np = (
            torch.cat(label_chunks, dim=0).reshape(-1, test_y.shape[-1]).float().cpu().numpy()
        )
        if not np.isfinite(preds).all():
            return float("nan")
        return float(r2_score(labels_np, preds, multioutput="uniform_average"))

    def forward_window(self, test_x, test_y, device):
        """Windowed decode used by eval-time L2 attacks."""
        test_x = test_x.to(device)
        test_y = test_y.to(device)
        window_size = min(self.window_size, test_x.shape[0])
        idx = _nonoverlapping_window_index(test_x.shape[0], window_size, test_x.device)
        if idx is None:
            empty_pred = test_x.new_zeros((0, self.linear.out_features))
            empty_y = test_y[:0]
            return empty_pred, empty_y
        with _decoder_precision_context(device, self.amp_enabled):
            window_x = test_x[idx]
            pred = self.forward(window_x, self._window_lengths(window_x, window_size))
        labels = test_y[idx]
        return pred.reshape(-1, pred.shape[-1]).float(), labels.reshape(-1, labels.shape[-1])
