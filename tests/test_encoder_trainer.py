"""Encoder trainer hook tests vs snapshotted advdec optimizer construction."""

import torch

from acorn.train.encoder_trainer import EncoderTrainer
from acorn.train.encoder_trainer_advdec import (
    ADAM_EPS,
    GRAD_CLIP_NORM,
    LR_END,
    WEIGHT_DECAY,
    AdvDecEncoderTrainer,
)
from tests.reference_advdec import reference_advdec_build_optimizer


def _dummy_trainer(cls, enc_lr: float = 0.02, n_batch: int = 100):
    return cls(
        model=None,
        bundles={},
        device=torch.device("cpu"),
        args={"enc_lr": enc_lr, "nBatch": n_batch},
    )


def test_default_trainer_is_adamw_no_scheduler():
    params = [torch.nn.Parameter(torch.randn(3, 3))]
    trainer = _dummy_trainer(EncoderTrainer, enc_lr=3e-5)
    opt = trainer.build_optimizer(params)
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.param_groups[0]["lr"] == 3e-5
    assert opt.param_groups[0]["weight_decay"] == 0.01
    assert trainer.build_scheduler(opt, 100) is None


def test_advdec_optimizer_matches_reference():
    enc_lr = 0.02
    n_batches = 50
    p_new = torch.nn.Parameter(torch.ones(4, 4))
    p_ref = torch.nn.Parameter(torch.ones(4, 4))
    trainer = _dummy_trainer(AdvDecEncoderTrainer, enc_lr=enc_lr, n_batch=n_batches)
    opt = trainer.build_optimizer([p_new])
    sched = trainer.build_scheduler(opt, n_batches)
    ref_opt, ref_sched = reference_advdec_build_optimizer([p_ref], enc_lr, n_batches)

    assert type(opt) is type(ref_opt)
    assert opt.param_groups[0]["lr"] == ref_opt.param_groups[0]["lr"]
    assert (
        opt.param_groups[0]["weight_decay"]
        == ref_opt.param_groups[0]["weight_decay"]
        == WEIGHT_DECAY
    )
    assert opt.param_groups[0]["eps"] == ref_opt.param_groups[0]["eps"] == ADAM_EPS
    assert type(sched) is type(ref_sched)
    assert sched.start_factor == ref_sched.start_factor == 1.0
    assert abs(sched.end_factor - ref_sched.end_factor) < 1e-12
    assert abs(sched.end_factor - LR_END / enc_lr) < 1e-12
    assert sched.total_iters == ref_sched.total_iters == n_batches


def test_advdec_scheduler_steps_match_reference():
    enc_lr = 0.02
    n_batches = 10
    p_new = torch.nn.Parameter(torch.ones(2, 2))
    p_ref = torch.nn.Parameter(torch.ones(2, 2))
    trainer = _dummy_trainer(AdvDecEncoderTrainer, enc_lr=enc_lr, n_batch=n_batches)
    opt = trainer.build_optimizer([p_new])
    sched = trainer.build_scheduler(opt, n_batches)
    ref_opt, ref_sched = reference_advdec_build_optimizer([p_ref], enc_lr, n_batches)
    lrs, ref_lrs = [], []
    for _ in range(n_batches):
        lrs.append(opt.param_groups[0]["lr"])
        ref_lrs.append(ref_opt.param_groups[0]["lr"])
        sched.step()
        ref_sched.step()
    assert lrs == ref_lrs
    assert abs(lrs[0] - enc_lr) < 1e-12
    assert abs(opt.param_groups[0]["lr"] - LR_END) < 1e-6
    assert abs(ref_opt.param_groups[0]["lr"] - LR_END) < 1e-6


def test_advdec_clip_grad_is_norm_5():
    p = torch.nn.Parameter(torch.ones(3) * 10.0)
    p.grad = torch.ones(3) * 10.0
    trainer = _dummy_trainer(AdvDecEncoderTrainer)
    trainer.clip_grad([p])
    assert p.grad is not None
    assert abs(float(p.grad.norm()) - GRAD_CLIP_NORM) < 1e-5


def test_default_clip_grad_is_noop():
    p = torch.nn.Parameter(torch.ones(3) * 10.0)
    p.grad = torch.ones(3) * 10.0
    before = p.grad.clone()
    trainer = _dummy_trainer(EncoderTrainer)
    trainer.clip_grad([p])
    assert torch.equal(p.grad, before)
