"""Tiny CPU bit-match tests for time-bin Offset36MultiEncoder vs the frozen reference."""

from __future__ import annotations

import torch

from acorn.models.encoder import AcornEncoder
from acorn.models.offset36_multi import Offset36MultiEncoder
from acorn.train.encoder_trainer import EncoderTrainer
from tests._helpers import copy_dropoutv2_into_multi
from tests.reference_offset36_gru import Offset36MultiEncoder as FrozenOffset36MultiEncoder
from tests.reference_offset36_gru import reference_build_encoder_optimizer


def _tiny_offset36_pair(session: str = "sess", n_neurons: int = 6, hidden: int = 16, out: int = 8):
    ref = FrozenOffset36MultiEncoder(hidden, out)
    prod = Offset36MultiEncoder(hidden, out)
    ref.add_session(session, n_neurons, use_smooth=False)
    prod.add_session(session, n_neurons, use_smooth=False)
    prod.load_state_dict(ref.state_dict())
    return ref, prod


def test_acorn_offset36_multi_matches_the_frozen_reference_forward():
    torch.manual_seed(0)
    session = "sess"
    ref, prod = _tiny_offset36_pair(session)
    ref.eval()
    prod.eval()
    x = torch.randn(2, 6, 40)
    with torch.no_grad():
        y_ref = ref(x, session)
        y_prod = prod(x, session)
    assert y_prod.shape == y_ref.shape
    assert torch.allclose(y_prod, y_ref, atol=1e-5, rtol=1e-5)


def test_timebin_single_dataset_trunk_matches_offset36_dropoutv2():
    from acorn._vendor import cebra

    torch.manual_seed(0)
    n_neurons, hidden_dim, embedding_dim = 6, 16, 8
    session_key = "s0"
    v2 = cebra.models.Offset36Dropoutv2(n_neurons, hidden_dim, embedding_dim)
    multi = Offset36MultiEncoder(hidden_dim, embedding_dim)
    sk = AcornEncoder._safe_key(session_key)
    multi.add_session(sk, n_neurons, use_smooth=False)
    copy_dropoutv2_into_multi(v2, multi, session_key)
    multi.eval()
    v2.eval()
    x = torch.randn(2, n_neurons, 36)
    with torch.no_grad():
        got = multi(x, sk)
        ref = v2(x)
        if ref.dim() == 2:
            ref = ref.unsqueeze(-1)
        if got.dim() == 2:
            got = got.unsqueeze(-1)
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_offset36_gru_one_adamw_step_matches_the_frozen_reference():
    torch.manual_seed(0)
    session = "sess"
    ref, prod = _tiny_offset36_pair(session)
    ref.eval()
    prod.eval()
    x = torch.randn(2, 6, 36)
    args = {"enc_lr": 3e-5, "nBatch": 1}
    prod_opt = EncoderTrainer(None, {}, torch.device("cpu"), args).build_optimizer(
        list(prod.parameters())
    )
    assert EncoderTrainer(None, {}, torch.device("cpu"), args).build_scheduler(prod_opt, 1) is None
    ref_opt, ref_sched = reference_build_encoder_optimizer(
        list(ref.parameters()),
        {
            "enc_optimizer": "adamw",
            "enc_lr": 3e-5,
            "enc_weight_decay": 0.01,
            "nBatch": 1,
        },
    )
    assert ref_sched is None
    assert isinstance(prod_opt, torch.optim.AdamW)
    assert isinstance(ref_opt, torch.optim.AdamW)

    prod.zero_grad(set_to_none=True)
    ref.zero_grad(set_to_none=True)
    prod(x, session).pow(2).mean().backward()
    ref(x, session).pow(2).mean().backward()
    prod_opt.step()
    ref_opt.step()
    for p_a, p_b in zip(prod.parameters(), ref.parameters(), strict=True):
        assert torch.allclose(p_a, p_b, atol=1e-5, rtol=1e-5)
