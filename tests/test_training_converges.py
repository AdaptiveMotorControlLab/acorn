"""Training makes progress: the contrastive (InfoNCE) loss goes down, with and without the
adversarial term, for motor (time-binned) and language (CTC) training.

Every run is a few seconds on CPU, on a tiny synthetic problem with real structure: neurons
that mix a slow latent trajectory, so nearby time bins are the positive pairs worth pulling
together. The datasets are replaced by in-memory arrays; the encoder, the contrastive
sampling, the PGD attack, the decoders and the metrics are the real code.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

import acorn.runners.multi_session as multi_session_runner
from acorn import AdvConfig, TrainConfig, train_model
from acorn.data.loader import DatasetLoader
from acorn.models.multi_session import MultiSessionModel
from acorn.models.sequence.multi_task_model import SequenceMultiTaskModel
from acorn.train.encoder_trainer import EncoderTrainer
from acorn.train.sequence.ctc_trainer import CtcTrainer
from tests._helpers import memorizable_session, smooth_latent_recording, tiny_sequence_config

CPU = torch.device("cpu")
N_NEURONS = 16


def _mean(values) -> float:
    return float(np.mean(values))


def _train_encoder(adv: bool, style: str = "channel", n_batch: int = 80):
    # The contrastive sampler draws from NumPy's global generator: seed it too, so the result does not
    # depend on which tests ran before in the same (xdist) worker.
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    spikes, labels = smooth_latent_recording()
    model = MultiSessionModel(hidden_dim=32, embedding_dim=8)
    model.add_session("s", num_neurons=N_NEURONS, n_labels=2, use_smooth=False)
    args = {
        "nBatch": n_batch,
        "batchSize": 32,
        "time_offset": 4,
        "temperature": 0.4,
        "enc_lr": 3e-3,
        "adv": adv,
        "adv_style": style,
        "adv_eps": 0.3,
        "adv_steps": 3,
        "encoder_val_checkpoint": False,
    }
    result = EncoderTrainer(model, {"s": {"train_x": spikes, "train_y": labels}}, CPU, args).run()
    return [row for row in result["history"] if row["phase"] == "encoder_step"]


def test_adversarial_training_decreases_the_clean_and_the_attacked_loss():
    """The full adversarial convergence runs for the default style (``channel``) only."""
    rows = _train_encoder(adv=True, style="channel")
    clean = [row["losses"]["s"] for row in rows]
    attacked = [row["adv"] for row in rows]
    assert len(rows) == 80
    assert all(np.isfinite(clean)) and all(np.isfinite(attacked))
    assert _mean(clean[-10:]) < 0.9 * _mean(clean[:10])
    assert _mean(attacked[-10:]) < 0.9 * _mean(attacked[:10])


@pytest.mark.parametrize("style", ["time_bin", "global"])
def test_the_other_adversarial_styles_train_with_finite_losses(style):
    """Cheap smoke: the style reaches the trainer and every clean and attacked loss is finite.

    The geometry of each style is checked in ``test_pgd_budget`` and ``test_adversarial``.
    """
    rows = _train_encoder(adv=True, style=style, n_batch=4)
    assert len(rows) == 4
    assert all(np.isfinite([row["losses"]["s"] for row in rows]))
    assert all(np.isfinite([row["adv"] for row in rows]))


# --------------------------------------------------------------- the full motor pipeline


def _synthetic_bundles(loader, dataset_keys, **_kwargs):
    spikes, labels = smooth_latent_recording(n_bins=400)
    return {
        key: {
            "dataset_key": key,
            "dataset_name": "synthetic",
            "dataset_group": "perich",  # no trial-level plot export
            "use_smooth": False,
            "xds_smooth": False,
            "n_neurons": N_NEURONS,
            "num_days": 1,
            "showcase_unseen_day": 0,
            "train_x": spikes[:320],
            "train_y": labels[:320],
            "test_x": spikes[320:],
            "test_y": labels[320:],
            "n_labels": 2,
            "zscore": False,
        }
        for key in dataset_keys
    }


@pytest.mark.parametrize("adv_enabled", [False, True], ids=["cebra", "acorn"])
def test_train_model_end_to_end_lowers_the_contrastive_loss(monkeypatch, adv_enabled):
    """CEBRA is ACORN without the adversarial term: both train through ``train_model``."""
    monkeypatch.setattr(multi_session_runner, "build_session_bundles", _synthetic_bundles)
    config = TrainConfig(
        dataset_keys=["perich_co_c_1"],
        n_batch=80,
        n_decoder_batches=3,
        batch_size=32,
        window=32,
        hidden_dim=32,
        embedding_dim=8,
        enc_lr=3e-3,
        encoder_val_checkpoint=False,
        decoder_val_checkpoint=False,
        adv=AdvConfig(enabled=adv_enabled, eps=0.3, steps=3),
        device="cpu",
    )
    DatasetLoader.reset()  # the loader is a singleton bound to the per-test data directory
    try:
        result = train_model(config)
    finally:
        DatasetLoader.reset()
    steps = [row for row in result.history if row["phase"] == "encoder_step"]
    losses = [row["losses"]["perich_co_c_1"] for row in steps]
    assert _mean(losses[-10:]) < 0.9 * _mean(losses[:10])
    assert ("adv" in steps[0]) is adv_enabled
    scores = result.metrics["per_dataset"]["perich_co_c_1"]
    assert np.isfinite(scores["r2_train"]) and np.isfinite(scores["r2_seen_test"])


# ---------------------------------------------------------------------- language (CTC)


@pytest.mark.parametrize("adv_enabled", [False, True], ids=["cebra", "acorn"])
def test_ctc_loss_decreases_on_a_memorizable_batch(adv_enabled):
    torch.manual_seed(0)
    session = memorizable_session()
    config = tiny_sequence_config(n_batch=60, adv=AdvConfig(enabled=adv_enabled, steps=2))
    model = SequenceMultiTaskModel(
        hidden_dim=config.hidden_dim,
        embedding_dim=config.embedding_dim,
        kernel=config.kernel,
        stride=config.stride,
        hidden=config.hidden,
        layers=config.layers,
        dropout=config.dropout,
    )
    model.add_session("nlp21", session.n_features, "nlp", use_smooth=False)
    model.add_task_head("nlp", session.num_classes)
    result = CtcTrainer(model, {"nlp21": session}, CPU, config).run()
    losses = [row["ctc"]["nlp21"] for row in result["history"] if row["phase"] == "ctc_step"]
    assert len(losses) == 60
    assert all(np.isfinite(losses))
    assert _mean(losses[-5:]) < 0.8 * _mean(losses[:5])
