"""Post-hoc per-session decoder training on frozen full-trajectory embeddings."""

from __future__ import annotations

import numpy as np
import torch

from acorn.data.splits import load_day_split
from acorn.log import get_logger, tqdm
from acorn.models.decoder_base import BaseGRUDecoder

#: ``TrainConfig`` decoder knob -> GRU decoder constructor kwarg.
DECODER_KNOBS: dict[str, str] = {
    "random_l2_noise": "random_l2_noise",
    "decoder_val_every": "kb_score_every",
    "decoder_min_epochs": "min_epochs",
    "decoder_patience": "patience",
    "decoder_amp_enabled": "amp_enabled",
    "decoder_score_window_batch_size": "score_window_batch_size",
    "decoder_force_packing": "force_packing",
    "decoder_adv_style": "adv_style",
    "decoder_adv_final_grad_clip": "final_adv_grad_clip",
    "decoder_adv_val_schedule": "val_schedule",
}


def set_decoder_knobs(args: dict) -> dict:
    """The knobs of ``DECODER_KNOBS`` that ``args`` sets (None, and False for plain flags, are unset)."""
    flags = {"random_l2_noise", "decoder_adv_val_schedule"}
    return {
        k: args[k]
        for k in DECODER_KNOBS
        if args.get(k) is not None and not (k in flags and not args[k])
    }


def decoder_overrides(args: dict) -> dict:
    """Decoder constructor kwargs for the knobs ``args`` sets."""
    return {DECODER_KNOBS[k]: v for k, v in set_decoder_knobs(args).items()}


TRAIN_DAY = 0  # the seen day: the one session the encoder and decoder are trained on
logger = get_logger(__name__)


def encode_full_trajectory(
    model, session_key: str, x: torch.Tensor, device: torch.device
) -> torch.Tensor:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model.transform(x.to(device), session_key).float()
    if was_training:
        model.train()
    return out


def resolve_probe_decoder(
    decoder_cls,
    decoder_adv: str = "off",
    mlp_decoder: bool = False,
):
    """Pick the decoder class: clean GRU, MLP, or a post-hoc adversarial GRU."""
    if mlp_decoder:
        from acorn.models.decoder_mlp import TwoLayerMLP

        return TwoLayerMLP, True
    if decoder_adv == "oneshot":
        from acorn.models.decoder_random_noise import RandomNoiseGRUDecoder

        return RandomNoiseGRUDecoder, False
    if decoder_adv == "pgd":
        from acorn.models.decoder_adversarial import AdversarialGRUDecoder

        return AdversarialGRUDecoder, False
    return decoder_cls, False


PROBE_GRU_HIDDEN = 512
PROBE_MLP_HIDDEN = 64


def build_probe_decoder(
    decoder_cls: type,
    decoder_kwargs: dict | None,
    *,
    embedding_dim: int,
    n_labels: int,
    device: torch.device,
    window_size: int = 256,
    decoder_adv: str = "off",
    mlp_decoder: bool = False,
    n_train_steps: int | None = None,
):
    """An unfitted probe decoder, as :func:`train_session_decoder` fits it and a saved run reloads it."""
    extra = dict(decoder_kwargs or {})
    probe_cls, is_mlp = resolve_probe_decoder(decoder_cls, decoder_adv, mlp_decoder)
    if is_mlp:
        return probe_cls(
            embedding_dim,
            PROBE_MLP_HIDDEN,
            n_labels,
            device=device,
            **{k: v for k, v in extra.items() if k not in {"window_size", "hidden", "adv_eps"}},
        )
    if n_train_steps is not None:
        extra["n_train_steps"] = n_train_steps
    return probe_cls(
        embedding_dim=embedding_dim,
        hidden=PROBE_GRU_HIDDEN,
        n_labels=n_labels,
        device=device,
        window_size=window_size,
        **extra,
    ).to(device)


def train_session_decoder(
    model,
    session_key: str,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    n_labels: int,
    device: torch.device,
    n_steps: int,
    seed: int = 42,
    use_val_checkpoint: bool = True,
    keep_best: bool = False,
    decoder_cls: type = BaseGRUDecoder,
    decoder_kwargs: dict | None = None,
    embedding_dim: int = 64,
    window_size: int = 256,
    decoder_adv: str = "off",
    mlp_decoder: bool = False,
):
    train_emb = encode_full_trajectory(model, session_key, train_x, device)
    decoder = build_probe_decoder(
        decoder_cls,
        decoder_kwargs,
        embedding_dim=embedding_dim,
        n_labels=n_labels,
        device=device,
        window_size=window_size,
        decoder_adv=decoder_adv,
        mlp_decoder=mlp_decoder,
        n_train_steps=n_steps,
    )
    decoder.fit(
        train_emb,
        train_y.to(device),
        seed=seed,
        use_val_checkpoint=use_val_checkpoint,
        keep_best=keep_best,
        n_train_steps=n_steps,
    )
    return decoder


def evaluate_embedding_decoders(
    model,
    loader,
    bundles: dict,
    device: torch.device,
    n_decoder_steps: int,
    seed: int = 42,
    decoder_val_checkpoint: bool = True,
    decoder_keep_best: bool = False,
    decoder_cls: type = BaseGRUDecoder,
    decoder_kwargs: dict | None = None,
    embedding_dim: int = 64,
    window_size: int = 256,
    decoder_adv: str = "off",
    mlp_decoder: bool = False,
) -> dict:
    """Fit per-session decoders on frozen embeddings and score R².

    Parameters
    ----------
    model
        Multi-session encoder container.
    loader
        Dataset loader used for extra days when present.
    bundles : dict
        Per-key arrays with ``train_x`` / ``train_y`` / ``test_x`` /
        ``test_y`` and metadata.
    device : torch.device
        Torch device.
    n_decoder_steps : int
        Decoder training steps.
    seed : int, optional
        RNG seed for decoder fitting.
    decoder_val_checkpoint : bool, optional
        Early-stop each decoder on validation R².
    decoder_keep_best: bool, optional
        Keep the best iteration weights, and return it at the end
    decoder_cls, decoder_kwargs, embedding_dim, window_size, decoder_adv, mlp_decoder
        Decoder constructor and evaluation settings. ``decoder_adv`` is ``off``,
        ``oneshot``, or ``pgd``.

    Returns
    -------
    dict
        Per-key metrics: ``r2_train``, ``r2_seen_test`` (seen-day test set),
        ``r2_unseen`` (day index to R² on the unseen days), ``r2_mean_unseen``,
        and ``r2_all_days`` (mean over the seen-day test set and the unseen days).
    """
    from acorn.data.registry import dataset_paper_name

    metrics = {}
    seen_test_scores: list[float] = []
    session_iter = tqdm(
        bundles.items(),
        total=len(bundles),
        desc="[Phase 2] Decoders",
    )
    for key, bundle in session_iter:
        decoder = train_session_decoder(
            model,
            key,
            bundle["train_x"],
            bundle["train_y"],
            bundle["n_labels"],
            device,
            n_decoder_steps,
            seed=seed,
            use_val_checkpoint=decoder_val_checkpoint,
            keep_best=decoder_keep_best,
            decoder_cls=decoder_cls,
            decoder_kwargs=decoder_kwargs,
            embedding_dim=embedding_dim,
            window_size=window_size,
            mlp_decoder=mlp_decoder,
            decoder_adv=decoder_adv,
        )
        model.set_session_decoder(key, decoder)

        train_emb = encode_full_trajectory(model, key, bundle["train_x"], device)
        test_emb = encode_full_trajectory(model, key, bundle["test_x"], device)
        r2_train = decoder.score(train_emb, bundle["train_y"], device)
        r2_seen_test = decoder.score(test_emb, bundle["test_y"], device)
        seen_test_scores.append(r2_seen_test)
        session_iter.set_postfix(
            session=key,
            seen_test=f"{r2_seen_test:.3f}",
            mean=f"{float(np.mean(seen_test_scores)):.3f}",
            refresh=False,
        )
        logger.info("--- %s (%s) ---", dataset_paper_name(key), bundle["dataset_name"])
        logger.info(
            "  decoder fit  : best_epoch=%s  val_R^2=%.3f",
            decoder.best_epoch_,
            decoder.best_val_r2_,
        )
        logger.info("  seen day %2d, train     : R² = %.3f", TRAIN_DAY, r2_train)
        logger.info("  seen day %2d, test      : R² = %.3f", TRAIN_DAY, r2_seen_test)
        unseen_scores = {}
        if bundle["num_days"] > 1:
            for day_idx in range(bundle["num_days"]):
                if day_idx == TRAIN_DAY:
                    continue
                _, day_x, _, day_y = load_day_split(
                    loader,
                    bundle["dataset_name"],
                    day_idx,
                    xds_smooth=bundle["xds_smooth"],
                    zscore=bool(bundle.get("zscore", False)),
                )
                day_emb = encode_full_trajectory(model, key, day_x, device)
                r2 = decoder.score(day_emb, day_y, device)
                unseen_scores[day_idx] = r2
                logger.info("  unseen day %2d          : R² = %.3f", day_idx, r2)
        mean_unseen = (
            float(np.mean(list(unseen_scores.values()))) if unseen_scores else float("nan")
        )
        all_days = [r2_seen_test, *unseen_scores.values()]
        r2_all_days = float(np.mean(all_days)) if all_days else float("nan")
        if unseen_scores:
            logger.info("  mean over unseen days  : R² = %.3f", mean_unseen)
        logger.info("  mean over all days     : R² = %.3f", r2_all_days)
        metrics[key] = {
            "dataset": key,
            "dataset_name": bundle["dataset_name"],
            "use_smooth": bundle["use_smooth"],
            "xds_smooth": bundle["xds_smooth"],
            "n_labels": bundle["n_labels"],
            "decoder_best_epoch": decoder.best_epoch_,
            "decoder_best_val_r2": decoder.best_val_r2_,
            "r2_train": r2_train,
            "r2_seen_test": r2_seen_test,
            "r2_unseen": unseen_scores,
            "r2_mean_unseen": mean_unseen,
            "r2_all_days": r2_all_days,
            "showcase_unseen_day": bundle["showcase_unseen_day"],
        }
    return metrics
