"""Encoder optimizer, scheduler, and clipping behavior."""

import torch
import torch.nn as nn

from acorn.train.encoder_trainer import EncoderTrainer

ADAM_EPS = 0.1
ADAM_WEIGHT_DECAY = 1e-5
ADAM_GRAD_CLIP = 5.0


def _dummy_trainer(enc_lr: float = 0.02, n_batch: int = 100, **args):
    return EncoderTrainer(
        model=None,
        bundles={},
        device=torch.device("cpu"),
        args={"enc_lr": enc_lr, "nBatch": n_batch, **args},
    )


def test_default_trainer_is_adamw_no_scheduler():
    params = [torch.nn.Parameter(torch.randn(3, 3))]
    trainer = _dummy_trainer(enc_lr=3e-5)
    opt = trainer.build_optimizer(params)
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.param_groups[0]["lr"] == 3e-5
    assert opt.param_groups[0]["weight_decay"] == 0.01
    assert trainer.build_scheduler(opt, 100) is None


def test_adam_relative_linear_decay_and_clip():
    enc_lr = 0.01
    n_batches = 4
    param = torch.nn.Parameter(torch.ones(3))
    trainer = _dummy_trainer(
        enc_lr=enc_lr,
        enc_optimizer="Adam",
        enc_lr_decay=0.1,
        enc_grad_clip=ADAM_GRAD_CLIP,
    )
    opt = trainer.build_optimizer([param])
    sched = trainer.build_scheduler(opt, n_batches)
    assert isinstance(opt, torch.optim.Adam)
    assert opt.param_groups[0]["eps"] == ADAM_EPS
    assert opt.param_groups[0]["weight_decay"] == ADAM_WEIGHT_DECAY
    assert sched.end_factor == 0.1
    assert sched.total_iters == n_batches

    param.grad = torch.full_like(param, 10.0)
    trainer.clip_grad([param])
    assert abs(float(param.grad.norm()) - ADAM_GRAD_CLIP) < 1e-5
    for _ in range(n_batches):
        opt.step()
        sched.step()
    assert abs(opt.param_groups[0]["lr"] - enc_lr * 0.1) < 1e-8


def test_adam_profile_one_step_matches_source_update():
    torch.manual_seed(0)
    enc_lr = 0.02
    n_batches = 5
    trained = nn.Linear(4, 3, bias=False)
    reference = nn.Linear(4, 3, bias=False)
    reference.load_state_dict(trained.state_dict())
    x = torch.randn(6, 4)

    trainer = _dummy_trainer(
        enc_lr=enc_lr,
        enc_optimizer="Adam",
        enc_lr_decay=0.1,
        enc_grad_clip=5.0,
    )
    trained_opt = trainer.build_optimizer(trained.parameters())
    trained_sched = trainer.build_scheduler(trained_opt, n_batches)
    reference_opt = torch.optim.Adam(reference.parameters(), lr=enc_lr, weight_decay=1e-5, eps=0.1)
    reference_sched = torch.optim.lr_scheduler.LinearLR(
        reference_opt, start_factor=1.0, end_factor=0.1, total_iters=n_batches
    )

    (trained(x).square().mean() * 1000).backward()
    (reference(x).square().mean() * 1000).backward()
    grad_norm = torch.linalg.vector_norm(
        torch.cat([p.grad.flatten() for p in trained.parameters()])
    )
    assert float(grad_norm) > 5
    trainer.clip_grad(trained.parameters())
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 5.0)
    trained_opt.step()
    reference_opt.step()
    trained_sched.step()
    reference_sched.step()

    for actual, expected in zip(trained.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    trained_lr = trained_opt.param_groups[0]["lr"]
    reference_lr = reference_opt.param_groups[0]["lr"]
    assert abs(trained_lr - reference_lr) < 1e-12


def test_default_clip_grad_is_noop():
    p = torch.nn.Parameter(torch.ones(3) * 10.0)
    p.grad = torch.ones(3) * 10.0
    before = p.grad.clone()
    trainer = _dummy_trainer()
    trainer.clip_grad([p])
    assert torch.equal(p.grad, before)
