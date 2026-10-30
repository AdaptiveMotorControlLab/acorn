"""offset36_gru_ets: encode-then-sample encoder trainer (CPU, synthetic sessions)."""

from __future__ import annotations

import json
import math

import pytest
import torch

from acorn.models.multi_session import MultiSessionModel
from acorn.models.registry import DEFAULT_RECIPE, get_recipe, list_recipes
from acorn.train.config import TrainConfig
from acorn.train.encode_then_sample import (
    CENTER,
    ChunkSchedule,
    EncodeThenSampleTrainer,
    sample_triples,
    timedelta_table,
)

DEV = torch.device("cpu")
N_NEURONS = 12


def _model(sessions=("s",), smooth=False):
    torch.manual_seed(0)
    model = MultiSessionModel(hidden_dim=16, embedding_dim=8)
    for k in sessions:
        model.add_session(k, num_neurons=N_NEURONS, n_labels=2, use_smooth=smooth)
    return model.to(DEV)


def _bundles(sessions=("s",), t=200):
    return {
        k: {"train_x": torch.randn(t, N_NEURONS), "train_y": torch.randn(t, 2)} for k in sessions
    }


def _args(**kw):
    args = {
        "nBatch": 3,
        "batchSize": 16,
        "time_offset": 4,
        "adv": False,
        "adv_steps": 2,
        "encoder_val_checkpoint": True,
        "encoder_min_epochs": 3,
        "encoder_patience": 3,
        "ets_chunk_len": 40,
        "ets_n_chunks": 3,
        "seed": 1,
    }
    args.update(kw)
    return args


def test_recipe_registered_and_default_unchanged():
    assert "offset36_gru_ets" in list_recipes()
    spec = get_recipe("offset36_gru_ets")
    assert spec.trainer_cls is EncodeThenSampleTrainer
    assert spec.decoder_cls is get_recipe(DEFAULT_RECIPE).decoder_cls
    assert spec.multi_cls is MultiSessionModel
    assert DEFAULT_RECIPE == "offset36_gru"
    assert get_recipe().name == "offset36_gru"


def test_chunk_encoding_matches_per_window_encoding():
    model = _model().eval()
    x = torch.randn(150, N_NEURONS)
    starts = [0, 37]
    chunk_len = 30
    chunks = torch.stack([x[s : s + chunk_len + 35].T for s in starts])
    with torch.no_grad():
        emb = model.encode_windows(chunks, "s")
        assert emb.shape == (2, 8, chunk_len)
        pool = EncodeThenSampleTrainer._encode_chunks(model, chunks, "s", chunk_len)
        for c, s in enumerate(starts):
            for k in (0, 7, chunk_len - 1):
                t = s + CENTER + k
                win = model.encode_windows(x[t - 18 : t + 18].T[None], "s")[0]
                torch.testing.assert_close(pool[c * chunk_len + k], win, atol=1e-5, rtol=1e-4)


def test_time_positives_stay_in_chunk_within_offset():
    n_chunks, chunk_len, offset = 4, 30, 5
    ref, pos, neg = sample_triples(2000, n_chunks, chunk_len, "time", offset)
    assert torch.equal(ref // chunk_len, pos // chunk_len)
    gap = (pos - ref).abs()
    assert gap.min() >= 1 and gap.max() <= offset
    assert neg.max() < n_chunks * chunk_len


def test_time_delta_positive_is_nearest_pool_label_to_query():
    y_full = torch.arange(20, dtype=torch.float32)[:, None] * 1.0
    diff = timedelta_table(y_full, 3)
    assert diff[:3].abs().sum() == 0 and torch.all(diff[3:] == 3)
    y_pool = torch.tensor([[0.0], [2.0], [5.0], [9.0]])
    g = torch.Generator().manual_seed(0)
    ref, pos, _ = sample_triples(
        50, 1, 4, "time_delta", 3, y_pool=y_pool, time_diff=diff, generator=g
    )
    g = torch.Generator().manual_seed(0)
    # Reproduce the draws: ref, neg, then diff_idx.
    torch.randint(0, 4, (50,), generator=g)
    torch.randint(0, 4, (50,), generator=g)
    d = diff[torch.randint(0, 20, (50,), generator=g)]
    query = y_pool[ref] + d
    dist = (y_pool[None, :, 0] - query).abs()
    dist[torch.arange(50), ref] = float("inf")  # never the reference itself
    expect = dist.argmin(dim=1)
    assert torch.equal(pos, expect)
    assert torch.all(pos != ref)


def test_schedule_no_shuffle_is_ordered_and_cyclic():
    sch = ChunkSchedule(n_bins=35 + 100, chunk_len=20, n_chunks=2, shuffle=False)
    got = [sch.next().tolist() for _ in range(4)]
    assert got == [[0, 20], [40, 60], [80, 0], [20, 40]]


def test_schedule_shuffle_permutes_epoch_with_valid_starts():
    sch = ChunkSchedule(n_bins=35 + 100, chunk_len=20, n_chunks=2, shuffle=True)
    for _ in range(10):
        s = sch.next()
        assert len(set(s.tolist())) == 2
        assert s.min() >= 0 and s.max() + 20 <= 100
    # One epoch (>= 4 chunks) shares a phase and never repeats a chunk.
    one = ChunkSchedule(n_bins=35 + 100, chunk_len=20, n_chunks=1, shuffle=True)
    epoch = [int(one.next()) for _ in range(4)]
    assert len(set(epoch)) == 4
    assert len({e % 20 for e in epoch}) == 1


def test_schedule_clamps_short_timeline():
    sch = ChunkSchedule(n_bins=60, chunk_len=128, n_chunks=16, shuffle=True)
    assert sch.chunk_len == 25 and sch.n_chunks == 1
    assert sch.next().tolist() == [0]


@pytest.mark.parametrize("adv,style", [(False, "channel"), (True, "time_bin"), (True, "channel")])
@pytest.mark.parametrize("positive", ["time", "time_delta"])
def test_end_to_end(adv, style, positive):
    if positive == "time" and (not adv or style == "channel"):
        pytest.skip("covered by the other combinations")
    model = _model(("a", "b"))
    args = _args(adv=adv, adv_style=style, adv_eps=0.5, ets_positive=positive)
    res = EncodeThenSampleTrainer(model, _bundles(("a", "b")), DEV, args).run()
    for key in (
        "encoder_best_step",
        "encoder_best_val_loss",
        "encoder_val_checkpoint",
        "session_adv_eps",
        "enc_lr",
        "history",
        "encoder_seconds",
        "encoder_steps_per_sec",
        "ets",
    ):
        assert key in res
    json.dumps(res)
    assert math.isfinite(res["encoder_best_val_loss"])
    rows = [r for r in res["history"] if r["phase"] == "encoder_step"]
    assert len(rows) == 3
    assert all(math.isfinite(v) for r in rows for v in r["losses"].values())
    if adv:
        assert all(math.isfinite(r["adv"]) for r in rows)
    assert res["ets"]["positive"] == positive
    assert res["ets"]["n_triples"] == 16


def test_val_loss_is_deterministic():
    model = _model()
    trainer = EncodeThenSampleTrainer(model, _bundles(), DEV, _args())
    st = trainer._settings()
    sessions = {
        "s": {
            "x": trainer.bundles["s"]["train_x"],
            "y": trainer.bundles["s"]["train_y"],
            "time_diff": timedelta_table(trainer.bundles["s"]["train_y"], 4),
        }
    }
    from acorn.train.encoder_trainer import _contrastive_criterion

    crit = _contrastive_criterion(0.4, DEV)
    eff = {"s": (40, 3)}
    a = trainer._val_loss(model, sessions, ["s"], crit, DEV, st, eff, 1)
    b = trainer._val_loss(model, sessions, ["s"], crit, DEV, st, eff, 1)
    assert a == b and math.isfinite(a)


def test_config_ets_fields():
    base = {"dataset_keys": ["iw_j"], "recipe": "offset36_gru_ets"}
    legacy = TrainConfig(**base).to_legacy_dict()
    assert legacy["ets_chunk_len"] == 128 and legacy["ets_n_chunks"] == 16
    assert legacy["ets_n_triples"] is None and legacy["ets_shuffle"] is False
    assert legacy["ets_positive"] == "auto"
    cfg = TrainConfig(**base, ets_chunk_len=64, ets_positive="time")
    assert cfg.to_legacy_dict()["ets_chunk_len"] == 64
    with pytest.raises(ValueError):
        TrainConfig(**base, ets_positive="bogus")
    with pytest.raises(ValueError):
        TrainConfig(**base, ets_chunk_len=0)


@pytest.mark.parametrize("recipe", ["offset36_gru", "offset36_cebra"])
def test_ets_fields_inert_for_other_recipes(recipe):
    """Other recipes see no ets_* keys: legacy dict and dumps match the pre-ETS config."""
    cfg = TrainConfig(dataset_keys=["iw_j"], recipe=recipe)
    assert not any(k.startswith("ets_") for k in cfg.to_legacy_dict())
    assert not any(k.startswith("ets_") for k in cfg.model_dump())
    assert not any(k.startswith("ets_") for k in json.loads(cfg.model_dump_json()))
    assert type(cfg)(**cfg.model_dump()) == cfg
    ets = TrainConfig(dataset_keys=["iw_j"], recipe="offset36_gru_ets")
    assert {k for k in ets.model_dump() if k.startswith("ets_")} == {
        "ets_chunk_len",
        "ets_n_chunks",
        "ets_n_triples",
        "ets_shuffle",
        "ets_positive",
    }
