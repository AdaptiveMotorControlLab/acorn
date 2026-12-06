"""The offset10 encoder trunk: parity with CEBRA's ``offset10-model``, encoder, recipes, packs.

The reference network comes from CEBRA's model registry. In CEBRA 0.6.1 the module attribute
``cebra.models.model.Offset10Model`` is shadowed by the tanh variant registered as
``offset10-model-mse-tanh``, so it must not be imported by name.
"""

from __future__ import annotations

import cebra
import pytest
import torch

from acorn.data.registry import get_dataset
from acorn.models.encoder import AcornEncoder
from acorn.models.offset36_multi import Offset10MultiEncoder, Offset36MultiEncoder
from acorn.models.registry import get_recipe, get_sequence_recipe, list_recipes

NUM_NEURONS = 7
NUM_UNITS = 12
NUM_OUTPUT = 5


def _copy_weights(vendored: torch.nn.Module, ours: Offset10MultiEncoder) -> None:
    convs = [m for m in vendored.net if isinstance(m, torch.nn.Conv1d)]
    skips = [m for m in vendored.net if type(m).__name__ == "_Skip"]
    assert len(convs) == 2 and len(skips) == 3
    ours.session_layer.session_dict["s"].load_state_dict(convs[0].state_dict())
    ours.last_layer_multi.session_dict["s"].load_state_dict(convs[1].state_dict())
    ours_skips = [m for m in ours.first_net if type(m).__name__ == "_Skip"]
    assert len(ours_skips) == 3
    for src, dst in zip(skips, ours_skips, strict=True):
        src_conv = next(m for m in src.module if isinstance(m, torch.nn.Conv1d))
        dst_conv = next(m for m in dst.module if isinstance(m, torch.nn.Conv1d))
        dst_conv.load_state_dict(src_conv.state_dict())


def _count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _pair():
    torch.manual_seed(0)
    vendored = cebra.models.init("offset10-model", NUM_NEURONS, NUM_UNITS, NUM_OUTPUT)
    ours = Offset10MultiEncoder(NUM_UNITS, NUM_OUTPUT)
    ours.add_session("s", NUM_NEURONS, use_smooth=False)
    _copy_weights(vendored, ours)
    return vendored.eval(), ours.eval()


def test_offset10_matches_cebra_offset10_model():
    vendored, ours = _pair()
    x = torch.randn(6, NUM_NEURONS, 10)
    with torch.no_grad():
        expected = vendored(x)
        actual = ours(x, "s")
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=1e-6)


def test_offset10_parameter_count_matches_cebra():
    vendored, ours = _pair()
    assert _count(vendored) == _count(ours)


def test_offset10_receptive_field_is_5_5():
    vendored, ours = _pair()
    for model in (vendored, ours):
        off = model.get_offset()
        assert (off.left, off.right) == (5, 5)


@pytest.fixture
def encoder10():
    enc = AcornEncoder(hidden_dim=16, embedding_dim=8, trunk="offset10")
    enc.add_session("k", num_neurons=NUM_NEURONS, use_smooth=False)
    return enc


def test_acorn_encoder_offset10_encode_keeps_length(encoder10):
    x = torch.randn(3, 25, NUM_NEURONS)
    lengths = torch.tensor([25, 20, 10])
    out, out_lengths = encoder10.encode(x, lengths, "k")
    assert out.shape == (3, 25, 8)
    assert torch.equal(out_lengths, lengths)


def test_acorn_encoder_offset10_encode_windows(encoder10):
    out = encoder10.encode_windows(torch.randn(4, NUM_NEURONS, 10), "k")
    assert out.shape == (4, 8)


def test_acorn_encoder_offset10_uses_offset10_trunk(encoder10):
    assert isinstance(encoder10.cebra, Offset10MultiEncoder)
    off = encoder10.get_offset()
    assert (off.left, off.right) == (5, 5)


def test_acorn_encoder_unknown_trunk_raises():
    with pytest.raises(ValueError):
        AcornEncoder(hidden_dim=16, embedding_dim=8, trunk="bad")


def test_acorn_encoder_default_trunk_is_offset36():
    enc = AcornEncoder(hidden_dim=16, embedding_dim=8)
    assert isinstance(enc.cebra, Offset36MultiEncoder)
    off = enc.get_offset()
    assert (off.left, off.right) == (18, 18)


def test_offset10_recipes_are_listed():
    names = list_recipes()
    assert "offset10_gru" in names and "offset10_ctc" in names


def test_offset10_gru_recipe_builds_offset10_encoder():
    model = get_recipe("offset10_gru").build_multi(hidden_dim=16, embedding_dim=8)
    assert isinstance(model.encoder.cebra, Offset10MultiEncoder)


def test_offset10_ctc_recipe_builds_offset10_encoder():
    model = get_sequence_recipe("offset10_ctc").build_multi(
        hidden_dim=16, embedding_dim=8, hidden=8, layers=1
    )
    assert isinstance(model.encoder.cebra, Offset10MultiEncoder)


def test_offset36_recipes_still_build_offset36_encoder():
    gru = get_recipe("offset36_gru").build_multi(hidden_dim=16, embedding_dim=8)
    ctc = get_sequence_recipe("offset36_ctc").build_multi(
        hidden_dim=16, embedding_dim=8, hidden=8, layers=1
    )
    assert isinstance(gru.encoder.cebra, Offset36MultiEncoder)
    assert isinstance(ctc.encoder.cebra, Offset36MultiEncoder)


def test_offset10_recipes_are_family_specific():
    with pytest.raises(KeyError):
        get_recipe("offset10_ctc")
    with pytest.raises(KeyError):
        get_sequence_recipe("offset10_gru")


def test_offset10_timebin_pack_round_trip(tmp_path):
    from acorn import load_pretrained
    from acorn.train.config import AdvConfig, TrainConfig
    from tests.test_pretrained import _assert_close_state, _build_timebin, _write_pack

    cfg = TrainConfig(
        dataset_keys=["iw_j"],
        recipe="offset10_gru",
        hidden_dim=16,
        embedding_dim=8,
        n_batch=1,
        n_decoder_batches=1,
        seed=0,
        adv=AdvConfig(enabled=False),
        device="cpu",
    )
    torch.manual_seed(0)
    model = _build_timebin(cfg)
    pack = tmp_path / "pack"
    _write_pack(pack, cfg, model, {"recipe": "offset10_gru"})
    result = load_pretrained(str(pack), device="cpu")
    assert isinstance(result.model.encoder.cebra, Offset10MultiEncoder)
    _assert_close_state(result.model, model)
    x = torch.randn(1, 40, get_dataset("iw_j").expected_n_neurons)
    lengths = torch.tensor([40])
    embs, _ = result.model.encode(x, lengths, "iw_j")
    assert embs.shape == (1, 40, cfg.embedding_dim)
