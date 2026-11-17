"""Encode-then-sample contrastive encoder training.

:class:`EncodeThenSampleTrainer` is the encoder loop for offset36_gru_ets.
"""

from __future__ import annotations

import copy
import time

import torch

from acorn.log import get_logger, trange
from acorn.train.adversarial import resolve_session_adv_eps
from acorn.train.encoder_trainer import LOG_EVERY, EncoderTrainer, _contrastive_criterion
from acorn.utils.amp import amp_ctx
from acorn.utils.l2_attack import (
    default_adv_alpha,
    fixed_radius_l2_noise,
    init_adv_noise,
    pgd_step,
    uses_pgd_loop,
)
from acorn.utils.validation import ENCODER_VAL_EVERY, early_stop_schedule

logger = get_logger(__name__)

#: Receptive field of the encoder minus one: a chunk of ``L + RF_EXTRA`` bins gives ``L`` embeddings.
RF_EXTRA = 35
#: Index of the window centre inside a 36-bin window (``Offset(18, 18)``).
CENTER = 18
#: Adversarial styles whose l2 ball spans the time axis (budget grows with chunk length).
_TIME_SPANNING_STYLES = frozenset({"channel", "global", "gaussian"})


class ChunkSchedule:
    """Chunk start indices for each encoder step.

    Shuffle draws a random phase and permutation per epoch; otherwise the
    same sequential tiling is reused.
    """

    def __init__(self, n_bins, chunk_len, n_chunks, shuffle, generator=None):
        usable = n_bins - RF_EXTRA  # valid starts s satisfy s + chunk_len <= usable
        if usable < 2:
            raise ValueError(
                f"Timeline of {n_bins} bins is too short for the 36-bin encoder (need > 37)."
            )
        self.requested = (int(chunk_len), int(n_chunks))
        self.usable = usable
        self.shuffle = bool(shuffle)
        self.chunk_len = min(int(chunk_len), usable)
        self.phase_max = min(self.chunk_len - 1, usable - self.chunk_len) if self.shuffle else 0
        # Chunks available in the worst-case phase bound how many a step may take.
        n_min = (usable - self.phase_max) // self.chunk_len
        self.n_chunks = max(1, min(int(n_chunks), n_min))
        self.generator = generator
        self._queue = torch.empty(0, dtype=torch.long)
        self._ptr = 0
        if (self.chunk_len, self.n_chunks) != self.requested:
            logger.info(
                "[ETS] timeline of %s bins: chunk_len %s -> %s, n_chunks %s -> %s",
                n_bins,
                self.requested[0],
                self.chunk_len,
                self.requested[1],
                self.n_chunks,
            )

    def _new_epoch(self) -> None:
        phase = int(torch.randint(self.phase_max + 1, (1,), generator=self.generator))
        k = (self.usable - phase) // self.chunk_len
        starts = phase + self.chunk_len * torch.arange(k)
        self._queue = starts[torch.randperm(k, generator=self.generator)]
        self._ptr = 0

    def next(self) -> torch.Tensor:
        """Return the chunk start indices ``(n_chunks,)`` for the next step."""
        n = self.n_chunks
        if not self.shuffle:
            total = self.usable // self.chunk_len
            idx = (self._ptr + torch.arange(n)) % total
            self._ptr = (self._ptr + n) % total
            return idx * self.chunk_len
        if self._ptr + n > len(self._queue):
            self._new_epoch()
        out = self._queue[self._ptr : self._ptr + n]
        self._ptr += n
        return out


def timedelta_table(y: torch.Tensor, delta: int) -> torch.Tensor:
    """``y[t] - y[t - delta]`` with zeros for ``t < delta`` (CEBRA ``TimedeltaDistribution``)."""
    diff = torch.zeros_like(y)
    diff[delta:] = y[delta:] - y[:-delta]
    return diff


def sample_triples(
    n_triples: int,
    n_chunks: int,
    chunk_len: int,
    mode: str,
    time_offset: int,
    y_pool: torch.Tensor | None = None,
    time_diff: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
):
    """Sample flat pool indices ``(ref, pos, neg)`` from ``n_chunks * chunk_len`` positions."""
    device = (
        time_diff.device
        if time_diff is not None
        else (y_pool.device if y_pool is not None else torch.device("cpu"))
    )
    if generator is not None:
        device = generator.device
    pool = n_chunks * chunk_len

    def randint(low, high, size):
        return torch.randint(low, high, size, device=device, generator=generator)

    ref = randint(0, pool, (n_triples,))
    neg = randint(0, pool, (n_triples,))
    if mode == "time":
        chunk, k = ref // chunk_len, ref % chunk_len
        mag = randint(1, time_offset + 1, (n_triples,))
        sign = randint(0, 2, (n_triples,)) * 2 - 1
        k2 = k + sign * mag
        k2 = torch.where((k2 < 0) | (k2 >= chunk_len), k - sign * mag, k2)
        pos = chunk * chunk_len + k2.clamp(0, chunk_len - 1)
    elif mode == "time_delta":
        if y_pool is None or time_diff is None:
            raise ValueError("time_delta sampling needs y_pool and time_diff")
        diff_idx = randint(0, len(time_diff), (n_triples,))
        query = y_pool[ref] + time_diff[diff_idx]
        dist = torch.cdist(query.float(), y_pool.float())
        # The reference itself is never its own positive: unlike the window recipe, ref and
        # pos would share one embedding here (no independent dropout), a trivial pair.
        dist[torch.arange(n_triples, device=device), ref] = float("inf")
        pos = dist.argmin(dim=1)
    else:
        raise ValueError("mode must be 'time' or 'time_delta'")
    return ref, pos, neg


class EncodeThenSampleTrainer(EncoderTrainer):
    """Encode-then-sample encoder loop (offset36_gru_ets)."""

    def _settings(self) -> dict:
        args = self.args
        conditional = args.get("conditional") or "time_delta"
        positive = args.get("ets_positive", "auto")
        if positive == "auto":
            positive = "time_delta" if conditional == "time_delta" else "time"
        if positive not in {"time", "time_delta"}:
            raise ValueError("ets_positive must be 'auto', 'time' or 'time_delta'")
        batch_size = args.get("batchSize", 256)
        n_triples = args.get("ets_n_triples")
        return {
            "chunk_len": int(args.get("ets_chunk_len", 128)),
            "n_chunks": int(args.get("ets_n_chunks", 16)),
            "n_triples": int(n_triples) if n_triples is not None else int(batch_size),
            "shuffle": bool(args.get("ets_shuffle", False)),
            "positive": positive,
        }

    @staticmethod
    def _encode_chunks(model, x, key, chunk_len) -> torch.Tensor:
        """Encode ``(n, neurons, chunk_len + 35)`` chunks to a flat pool ``(n * chunk_len, d)``.

        Pool index ``c * chunk_len + k`` is the embedding of the window centred at
        ``start_c + 18 + k``.
        """
        emb = model.encode_windows(x, key)
        if emb.dim() == 2:  # chunk_len == 1 collapses the time axis
            emb = emb.unsqueeze(-1)
        return emb.permute(0, 2, 1).reshape(-1, emb.shape[1])

    def _step_sampling(self, st, schedule, session):
        """Chunk inputs, pool labels and triple indices for one step of one session."""
        L = schedule.chunk_len
        starts = schedule.next().to(session["x"].device)
        span = torch.arange(L + RF_EXTRA, device=starts.device)
        x = session["x"][starts[:, None] + span].permute(0, 2, 1).contiguous()
        y_pool = None
        if st["positive"] == "time_delta":
            centers = starts[:, None] + CENTER + torch.arange(L, device=starts.device)
            y_pool = session["y"][centers.reshape(-1)]
        return x, y_pool

    def _val_loss(self, model, sessions, names, criterion, device, st, eff, seed) -> float:
        """Encode-then-sample InfoNCE on fixed chunks and triples (same every call)."""
        model.eval()
        losses = []
        with torch.no_grad():
            for key in names:
                sess = sessions[key]
                cpu_gen = torch.Generator().manual_seed(seed)
                dev_gen = torch.Generator(device=device).manual_seed(seed)
                # Fixed random chunks; shuffle=True so one step samples across the timeline.
                sched = ChunkSchedule(
                    sess["x"].shape[0], eff[key][0], eff[key][1], True, generator=cpu_gen
                )
                x, y_pool = self._step_sampling(st, sched, sess)
                with amp_ctx(device):
                    pool = self._encode_chunks(model, x, key, sched.chunk_len)
                    ref, pos, neg = sample_triples(
                        st["n_triples"],
                        sched.n_chunks,
                        sched.chunk_len,
                        st["positive"],
                        self.args.get("time_offset", 4),
                        y_pool=y_pool,
                        time_diff=sess["time_diff"],
                        generator=dev_gen,
                    )
                    loss, _, _ = criterion(pool[ref], pool[pos], pool[neg])
                if torch.isfinite(loss):
                    losses.append(float(loss.item()))
        model.encoder.train(True)
        return sum(losses) / len(losses) if losses else float("inf")

    def _adv_step(
        self, model, optimizer, enc_params, criterion, key, x, ref, pos, neg, L, eps, style
    ):
        """PGD on the chunk input (refs only), then a second optimizer step."""
        args = self.args
        steps = args.get("adv_steps", 10)
        alpha = args.get("adv_alpha")
        alpha = alpha if alpha is not None else default_adv_alpha(eps, steps, style)
        cache = bool(args.get("adv_cache_pos_neg", True))
        device = x.device
        x_adv = init_adv_noise(x, eps, style, device)
        if uses_pgd_loop(style):
            if cache:
                with torch.no_grad(), amp_ctx(device):
                    clean = self._encode_chunks(model, x, key, L)
                    p_fixed, n_fixed = clean[pos], clean[neg]
            x_adv.requires_grad_(True)
            for _ in range(steps):
                with amp_ctx(device):
                    r_adv = self._encode_chunks(model, x_adv, key, L)[ref]
                    if cache:
                        p, n = p_fixed, n_fixed
                    else:
                        clean = self._encode_chunks(model, x, key, L)
                        p, n = clean[pos], clean[neg]
                    adv_loss, _, _ = criterion(r_adv, p, n)
                (grad_x,) = torch.autograd.grad(adv_loss, x_adv)
                x_adv = pgd_step(x_adv, grad_x, x, eps, alpha, style)
                x_adv.requires_grad_(True)
            x_adv.requires_grad_(False)
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx(device):
            r_adv = self._encode_chunks(model, x_adv, key, L)[ref]
            clean = self._encode_chunks(model, x, key, L)
            adv_loss, _, _ = criterion(r_adv, clean[pos], clean[neg])
        if torch.isfinite(adv_loss):
            adv_loss.backward()
            self.clip_grad(enc_params)
            optimizer.step()
        return adv_loss

    def run(self) -> dict:
        model, bundles, device, args = self.model, self.bundles, self.device, self.args

        n_batches = args["nBatch"]
        time_offset = args.get("time_offset", 4)
        temperature = args.get("temperature", 0.4)
        enc_lr = args.get("enc_lr", 3e-5)
        adv = args.get("adv", True)
        random_l2_noise = bool(args.get("random_l2_noise", False))
        # Deferred: config imports the recipe registry, which imports this module.
        from acorn.train.config import AdvConfig

        adv_eps = args.get("adv_eps", AdvConfig().eps)
        adv_eps_mode = args.get("adv_eps_mode", "fixed")
        adv_norm = args.get("adv_norm", "l2")
        adv_style = args.get("adv_style", "channel")
        use_val_checkpoint = args.get("encoder_val_checkpoint", True)
        val_every = max(1, int(args.get("encoder_val_every", ENCODER_VAL_EVERY)))
        min_epochs = args.get("encoder_min_epochs")
        patience = args.get("encoder_patience")
        rel_min, rel_pat = early_stop_schedule(n_batches)
        min_epochs = min_epochs if min_epochs is not None else rel_min
        patience = patience if patience is not None else rel_pat
        seed = int(args.get("seed", 42))
        st = self._settings()

        criterion = _contrastive_criterion(temperature, device)
        enc_params = list(model.encoder_parameters())
        optimizer = self.build_optimizer(enc_params)
        scheduler = self.build_scheduler(optimizer, n_batches)

        model.freeze_decoder()
        model.unfreeze_encoder()
        model.encoder_train(True)
        model.decoder_train(False)

        session_names = list(bundles.keys())
        session_adv_eps = (
            resolve_session_adv_eps(bundles, adv_eps, adv_eps_mode)
            if adv or random_l2_noise
            else {}
        )
        sessions, schedules, eff = {}, {}, {}
        for key in session_names:
            x = torch.as_tensor(bundles[key]["train_x"], device=device, dtype=torch.float32)
            y = torch.as_tensor(bundles[key]["train_y"], device=device, dtype=torch.float32)
            sessions[key] = {"x": x, "y": y, "time_diff": timedelta_table(y, time_offset)}
            schedules[key] = ChunkSchedule(
                x.shape[0], st["chunk_len"], st["n_chunks"], st["shuffle"]
            )
            eff[key] = (schedules[key].chunk_len, schedules[key].n_chunks)
        logger.info(
            "[ETS] chunk_len=%s n_chunks=%s n_triples=%s shuffle=%s positive=%s",
            st["chunk_len"],
            st["n_chunks"],
            st["n_triples"],
            st["shuffle"],
            st["positive"],
        )

        def adv_eps_for(key, L):
            if adv_style in _TIME_SPANNING_STYLES:
                return session_adv_eps[key] * ((L + RF_EXTRA) / 36) ** 0.5
            return session_adv_eps[key]

        last_losses = {n: torch.tensor(0.0) for n in session_names}
        last_adv = torch.tensor(0.0)
        best_step = 0
        best_val_loss = float("inf")
        bad = 0
        best_state = None
        last_eval_step = 0
        history: list[dict] = []
        steps_done = 0

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in trange(n_batches, desc="[Phase 1] Encoder (encode-then-sample)"):
            model.encoder.train(True)
            key = session_names[step % len(session_names)]
            sess, sched = sessions[key], schedules[key]
            L = sched.chunk_len

            optimizer.zero_grad(set_to_none=True)
            x, y_pool = self._step_sampling(st, sched, sess)
            ref, pos, neg = sample_triples(
                st["n_triples"],
                sched.n_chunks,
                L,
                st["positive"],
                time_offset,
                y_pool=y_pool,
                time_diff=sess["time_diff"],
            )
            with amp_ctx(device):
                pool = self._encode_chunks(model, x, key, L)
                if random_l2_noise and not adv:
                    noisy = x + fixed_radius_l2_noise(x, adv_eps_for(key, L), adv_style)
                    r = self._encode_chunks(model, noisy, key, L)[ref]
                else:
                    r = pool[ref]
                loss, _, _ = criterion(r, pool[pos], pool[neg])
            last_losses[key] = loss.detach()

            if torch.isfinite(loss):
                loss.backward()
                self.clip_grad(enc_params)
                optimizer.step()

            if adv and adv_norm == "l2":
                last_adv = self._adv_step(
                    model,
                    optimizer,
                    enc_params,
                    criterion,
                    key,
                    x,
                    ref,
                    pos,
                    neg,
                    L,
                    adv_eps_for(key, L),
                    adv_style,
                )

            if scheduler is not None:
                scheduler.step()
            steps_done += 1

            if use_val_checkpoint and (step % val_every == 0 or step == n_batches - 1):
                vloss = self._val_loss(
                    model, sessions, session_names, criterion, device, st, eff, seed
                )
                if vloss < best_val_loss:
                    best_val_loss = vloss
                    best_step = step + 1
                    bad = 0
                    best_state = copy.deepcopy(model.state_dict())
                    history.append(
                        {
                            "phase": "encoder_best",
                            "step": best_step,
                            "val_loss": float(best_val_loss),
                        }
                    )
                elif best_step == 0 and vloss < float("inf"):
                    best_val_loss = vloss
                    best_step = step + 1
                    best_state = copy.deepcopy(model.state_dict())
                    history.append(
                        {
                            "phase": "encoder_best",
                            "step": best_step,
                            "val_loss": float(best_val_loss),
                        }
                    )
                else:
                    if step >= min_epochs - patience:
                        bad += step - last_eval_step
                last_eval_step = step
            if use_val_checkpoint and bad >= patience:
                logger.info(
                    "[EncEarlyStop] step=%s, best_step=%s, best_val_loss=%.4f",
                    step + 1,
                    best_step,
                    best_val_loss,
                )
                break

            record = {
                "phase": "encoder_step",
                "step": step,
                "losses": {k: float(last_losses[k].item()) for k in session_names},
            }
            if adv:
                record["adv"] = float(last_adv.item())
            if use_val_checkpoint:
                record["val_loss"] = float(best_val_loss) if best_val_loss < float("inf") else None
            history.append(record)
            if step % LOG_EVERY == 0:
                parts = "  ".join(f"{k}={last_losses[k].item():.4f}" for k in session_names)
                adv_tag = f"  adv={last_adv.item():.4f}" if adv else ""
                val_tag = f"  val_loss={best_val_loss:.4f}" if use_val_checkpoint else ""
                logger.info("[enc %5d/%s]  %s%s%s", step, n_batches, parts, adv_tag, val_tag)

        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0

        if use_val_checkpoint and best_state is not None:
            model.load_state_dict(best_state)
            logger.info("[EncBestCheckpoint] step=%s, val_loss=%.4f", best_step, best_val_loss)
        elif use_val_checkpoint and best_step == 0:
            best_step = 1
            logger.info(
                "[EncBestCheckpoint] step=1 (no improvement tracked), val_loss=%.4f",
                best_val_loss,
            )

        metrics = {
            "encoder_best_step": best_step if use_val_checkpoint else n_batches,
            "encoder_best_val_loss": best_val_loss if use_val_checkpoint else float("nan"),
            "encoder_val_checkpoint": use_val_checkpoint,
            "session_adv_eps": session_adv_eps,
            "enc_lr": enc_lr,
            "history": history,
            "encoder_seconds": float(seconds),
            "encoder_steps_per_sec": float(steps_done / seconds) if seconds > 0 else float("nan"),
            "ets": {
                "chunk_len": {k: eff[k][0] for k in session_names},
                "n_chunks": {k: eff[k][1] for k in session_names},
                "n_triples": st["n_triples"],
                "shuffle": st["shuffle"],
                "positive": st["positive"],
            },
        }
        if (
            val_every != ENCODER_VAL_EVERY
            or args.get("encoder_min_epochs") is not None
            or args.get("encoder_patience") is not None
        ):
            metrics["encoder_val_every"] = val_every
            metrics["encoder_min_epochs"] = min_epochs
            metrics["encoder_patience"] = patience
        if random_l2_noise:
            metrics["random_l2_noise_eps"] = session_adv_eps
            metrics["random_l2_noise_style"] = adv_style
        return metrics
