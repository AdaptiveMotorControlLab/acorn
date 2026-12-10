"""ACORN's additions on top of the PyPI ``cebra`` package.

ACORN used to ship a modified copy of CEBRA. This module holds the few pieces of that fork
ACORN still needs, written as subclasses of the released CEBRA API:

* :class:`SignedTimeContrastive`: time-contrastive sampling whose positive may lie before or
  after the reference (``time_positive="both"``).
* :class:`SignedContinuousDataLoader` and :class:`SignedFullDataLoader`: CEBRA's loaders, with
  the signed sampler for ``conditional="time"``.
* :class:`AdversarialSingleSessionSolver`: CEBRA's single-session solver with the L2 PGD
  adversarial update used by the ``offset36_cebra`` recipe.
* :class:`AcornCEBRA`: the sklearn ``CEBRA`` estimator wired to the two classes above.

The sampling and update code is carried over unchanged from the fork, so training gives the
same numbers as before.
"""

from __future__ import annotations

import dataclasses
import inspect

import cebra
import torch
from cebra.data.single_session import ContinuousDataLoader, FullDataLoader
from cebra.distributions.continuous import TimeContrastive
from cebra.solver.single_session import SingleSessionSolver

__all__ = [
    "AcornCEBRA",
    "AdversarialSingleSessionSolver",
    "SignedContinuousDataLoader",
    "SignedFullDataLoader",
    "SignedTimeContrastive",
    "amp_ctx",
]


class SignedTimeContrastive(TimeContrastive):
    """:class:`cebra.distributions.TimeContrastive` with an optional signed positive.

    Args:
        signed: If True, the positive is 1 to ``time_offset`` samples before or after the
            reference (offset and direction drawn at random, clamped to the first and last
            sample), and the prior covers every sample. If False, this is CEBRA's sampler:
            the positive is exactly ``time_offset`` samples after the reference.

    Other arguments are those of :class:`~cebra.distributions.TimeContrastive`.
    """

    def __init__(self, *args, signed: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.signed = signed

    def sample_prior(self, num_samples: int, offset=None) -> torch.Tensor:
        """Uniform over ``[0, T)`` if ``signed``, else CEBRA's ``[0, T - time_offset)``."""
        if self.signed:
            if offset is not None:
                raise NotImplementedError("An offset is not supported for the time prior.")
            return self.randint(0, self.num_samples, (num_samples,))
        return super().sample_prior(num_samples, offset)

    def sample_conditional(
        self, reference_idx: torch.Tensor, trial_ids=None, trial_borders=None
    ) -> torch.Tensor:
        """Positive indices for ``reference_idx``.

        If ``trial_ids`` (trial of each sample) and ``trial_borders`` (start index of each
        trial, plus the end) are given, positives are clamped into the reference's trial.
        """
        if self.signed:
            step = self.randint(1, self.time_offset + 1, reference_idx.shape)
            sign = self.randint(0, 2, reference_idx.shape) * 2 - 1
            conditional_idx = (reference_idx + sign * step).clamp(0, self.num_samples - 1)
        else:
            conditional_idx = reference_idx + self.time_offset
        if trial_ids is not None and trial_borders is not None:
            trial_id = trial_ids[reference_idx]
            start = trial_borders[trial_id]
            end = trial_borders[trial_id + 1]
            conditional_idx = torch.minimum(torch.maximum(conditional_idx, start), end - 1)
        return conditional_idx


class _SignedTimeMixin:
    """Swap in :class:`SignedTimeContrastive` for ``conditional="time"``."""

    def _init_distribution(self):
        if self.conditional == "time":
            self.distribution = SignedTimeContrastive(
                time_offset=self.time_offset,
                num_samples=len(self.dataset.neural),
                device=self.device,
                signed=self.signed_time_offset,
            )
        else:
            super()._init_distribution()


@dataclasses.dataclass
class SignedContinuousDataLoader(_SignedTimeMixin, ContinuousDataLoader):
    """:class:`cebra.data.ContinuousDataLoader` with ``signed_time_offset``."""

    signed_time_offset: bool = dataclasses.field(default=False)


@dataclasses.dataclass
class SignedFullDataLoader(_SignedTimeMixin, FullDataLoader):
    """:class:`cebra.data.FullDataLoader` with ``signed_time_offset``."""

    signed_time_offset: bool = dataclasses.field(default=False)


def amp_ctx(device: torch.device):
    """bfloat16 autocast on CUDA, disabled elsewhere."""
    use_cuda = device.type == "cuda"
    return torch.autocast("cuda" if use_cuda else "cpu", dtype=torch.bfloat16, enabled=use_cuda)


@dataclasses.dataclass
class AdversarialSingleSessionSolver(SingleSessionSolver):
    """Single-session solver with an optional L2 PGD adversarial update after each step.

    Each step first takes CEBRA's contrastive update (bfloat16 autocast on CUDA). With
    ``training_mode="adversarial"`` it then perturbs the reference inputs: a random start in
    the per-timestep L2 ball of radius ``adv_epsilon``, ``adv_steps`` normalised-gradient
    ascent steps of size ``adv_alpha`` with projection back into the ball, and a second
    optimiser step on the loss at the perturbed reference.

    Args:
        training_mode: ``"clean"`` or ``"adversarial"``.
        adv_epsilon: Radius of the per-timestep L2 ball.
        adv_alpha: Step size of each ascent step.
        adv_steps: Number of ascent steps.
        attack_norm: Only ``"l2"`` is supported.
    """

    training_mode: str = "clean"
    adv_epsilon: float = 0.05
    adv_alpha: float = 0.01
    adv_steps: int = 10
    attack_norm: str = "l2"

    def __post_init__(self):
        super().__post_init__()
        if self.training_mode not in ("clean", "adversarial"):
            raise ValueError(f"Unknown training_mode {self.training_mode!r}.")
        if self.attack_norm != "l2":
            raise ValueError(f"Only attack_norm='l2' is supported, got {self.attack_norm!r}.")

    def step(self, batch: cebra.data.Batch) -> dict:
        self.optimizer.zero_grad()
        device = batch.reference.device
        with amp_ctx(device):
            pred = self._inference(batch)
            loss, align, uniform = self.criterion(pred.reference, pred.positive, pred.negative)
        loss.backward()
        self.optimizer.step()

        self.history.append(loss.item())
        stats = dict(
            pos=align.item(),
            neg=uniform.item(),
            total=loss.item(),
            temperature=self.criterion.temperature,
        )
        if self.training_mode == "adversarial":
            self._l2_adversarial_update(batch, device)
        for k, v in stats.items():
            self.log[k].append(v)
        return stats

    def _l2_adversarial_update(self, batch: cebra.data.Batch, device: torch.device) -> None:
        self.optimizer.zero_grad()
        adv_eps, adv_alpha, adv_steps = self.adv_epsilon, self.adv_alpha, self.adv_steps

        # Inputs are (batch, channels, time); the ball is per timestep over channels.
        x_adv = batch.reference.clone().detach().permute(0, 2, 1)
        noise = torch.randn_like(x_adv)
        noise_norm = noise.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
        noise_normalized = noise / noise_norm
        noise_normalized *= (
            torch.rand((noise.shape[0], noise.shape[1], 1), device=noise.device) * adv_eps
        )
        x_adv = x_adv + noise_normalized
        x_adv = x_adv.permute(0, 2, 1)
        x_adv.requires_grad_(True)

        for _ in range(adv_steps):
            if x_adv.grad is not None:
                x_adv.grad.zero_()
            with amp_ctx(device):
                adv_b = cebra.data.Batch(
                    reference=x_adv, positive=batch.positive, negative=batch.negative
                )
                adv_out = self._inference(adv_b)
                adv_loss, _, _ = self.criterion(
                    adv_out.reference, adv_out.positive, adv_out.negative
                )
            (grad,) = torch.autograd.grad(adv_loss, x_adv, retain_graph=False, create_graph=False)
            with torch.no_grad():
                grad = grad.permute(0, 2, 1)
                x_adv = x_adv.permute(0, 2, 1)
                grad_norm = grad.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
                grad_normalized = grad / grad_norm
                x_adv = (x_adv + adv_alpha * grad_normalized).detach()
                delta = x_adv - batch.reference.permute(0, 2, 1)
                delta_norm = delta.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
                scale = torch.clamp(adv_eps / delta_norm, max=1.0)
                delta = delta * scale
                x_adv = (batch.reference + delta.permute(0, 2, 1)).detach()
                x_adv.requires_grad_(True)

        adv_b = cebra.data.Batch(reference=x_adv, positive=batch.positive, negative=batch.negative)
        with amp_ctx(device):
            out = self._inference(adv_b)
            adv_total, _, _ = self.criterion(out.reference, out.positive, out.negative)
        adv_total.backward()
        self.optimizer.step()


_ACORN_PARAMS = (
    "signed_time_offsets",
    "training_mode",
    "adv_epsilon",
    "adv_alpha",
    "adv_steps",
    "attack_norm",
)


class AcornCEBRA(cebra.CEBRA):
    """sklearn ``CEBRA`` with signed time offsets and L2 adversarial training.

    Takes every argument of :class:`cebra.CEBRA`, plus:

    Args:
        signed_time_offsets: Draw positives before or after the reference when training on
            time alone (:class:`SignedTimeContrastive`); ignored for other conditionals.
        training_mode, adv_epsilon, adv_alpha, adv_steps, attack_norm: Passed to
            :class:`AdversarialSingleSessionSolver`.

    Only single-session fitting is supported.
    """

    def __init__(
        self,
        *,
        signed_time_offsets: bool = False,
        training_mode: str = "clean",
        adv_epsilon: float = 0.05,
        adv_alpha: float = 0.01,
        adv_steps: int = 10,
        attack_norm: str = "l2",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.signed_time_offsets = signed_time_offsets
        self.training_mode = training_mode
        self.adv_epsilon = adv_epsilon
        self.adv_alpha = adv_alpha
        self.adv_steps = adv_steps
        self.attack_norm = attack_norm

    @classmethod
    def _get_param_names(cls):
        # sklearn reads parameter names from ``__init__``; include CEBRA's as well.
        base = [p for p in inspect.signature(cebra.CEBRA.__init__).parameters if p != "self"]
        return sorted(set(base) | set(_ACORN_PARAMS))

    def _prepare_loader(self, dataset, max_iterations, is_multisession):
        loader, solver_name = super()._prepare_loader(dataset, max_iterations, is_multisession)
        if is_multisession:
            raise NotImplementedError("AcornCEBRA supports single-session fitting only.")
        signed_cls = {
            ContinuousDataLoader: SignedContinuousDataLoader,
            FullDataLoader: SignedFullDataLoader,
        }.get(type(loader))
        if signed_cls is not None and loader.conditional == "time":
            fields = {f.name: getattr(loader, f.name) for f in dataclasses.fields(loader) if f.init}
            loader = signed_cls(**fields, signed_time_offset=self.signed_time_offsets)
        # As in the fork, signed_time_offsets has no effect unless sampling by time alone.
        return loader, solver_name

    def _prepare_fit(self, X, *y):
        solver, model, loader, is_multisession = super()._prepare_fit(X, *y)
        if is_multisession:
            raise NotImplementedError("AcornCEBRA supports single-session fitting only.")
        if type(solver) is not SingleSessionSolver:
            # Full-batch (batch_size=None), hybrid and dynamics-model fits use other solvers.
            raise NotImplementedError(
                "AcornCEBRA supports mini-batch contrastive fitting only: set batch_size and "
                f"leave hybrid and dynamics_model_architecture off (got {type(solver).__name__})."
            )
        solver = AdversarialSingleSessionSolver(
            model=solver.model,
            criterion=solver.criterion,
            optimizer=solver.optimizer,
            tqdm_on=solver.tqdm_on,
            training_mode=self.training_mode,
            adv_epsilon=self.adv_epsilon,
            adv_alpha=self.adv_alpha,
            adv_steps=self.adv_steps,
            attack_norm=self.attack_norm,
        )
        solver.to(self.device_)
        return solver, model, loader, is_multisession
