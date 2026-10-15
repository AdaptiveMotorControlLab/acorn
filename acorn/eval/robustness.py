"""Robustness of a trained motor model: clean, Gaussian noise, and PGD attack R²."""

from __future__ import annotations

from typing import Any

import torch

from acorn.data.aliases import normalize_dataset_key
from acorn.eval.adv import l2_attack_eval
from acorn.eval.noise import add_gaussian_noise, score_under_gaussian_noise

__all__ = ["evaluate_robustness", "load_eval_data"]

# Paper values: Gaussian sigma = 0.75, PGD L2 budget epsilon = 0.5 with 10 steps.
PAPER_SIGMA = 0.75
PAPER_EPS = 0.5
PAPER_STEPS = 10


def load_eval_data(
    dataset_key: str,
    *,
    day: int = 0,
    zscore: bool = False,
    assume_yes: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Test-set neural bins and labels of one dataset (and recording day).

    Parameters
    ----------
    dataset_key : str
        Motor dataset key or paper name (``"iw_j"``, ``"CO-C 1"``, ...).
    day : int, optional
        Recording day index for macaque datasets: ``0`` is the seen day (its test
        split), any other value an unseen day. Perich and hippocampus sessions
        have a single day.
    zscore : bool, optional
        Must match the ``zscore`` used for training.
    assume_yes : bool, optional
        Skip download confirmation prompts.

    Returns
    -------
    (torch.Tensor, torch.Tensor)
        ``x`` of shape ``(T, n_neurons)`` and ``y`` of shape ``(T, n_labels)``.
    """
    from acorn.data.registry import DATASET_REGISTRY, DATASETS, dataset_loading_flags

    key = normalize_dataset_key(dataset_key)
    if key not in DATASET_REGISTRY:
        raise KeyError(f"{dataset_key!r} is not a motor dataset")
    spec = DATASET_REGISTRY[key]
    if spec.dataset_group == "macaque":
        from acorn.data.loader import DatasetLoader
        from acorn.data.splits import load_day_split
        from acorn.utils.constants import DATA_DIR

        name = DATASETS[key]
        _, xds_smooth = dataset_loading_flags(name)
        loader = DatasetLoader(data_root_dir=str(DATA_DIR))
        loader.assume_yes = assume_yes
        _, test_x, _, test_y = load_day_split(
            loader, name, int(day), xds_smooth=xds_smooth, zscore=zscore, assume_yes=assume_yes
        )
        return test_x.float(), test_y.float()
    if int(day) != 0:
        raise ValueError(f"{dataset_key!r} has a single recording day (day=0)")
    if spec.dataset_group == "perich":
        from acorn.data.groups.perich.load import load_perich_session

        arrays = load_perich_session(spec, assume_yes=assume_yes, zscore=zscore)
    elif spec.dataset_group == "hippo":
        from acorn.data.groups.hippo.load import load_hippo_session

        arrays = load_hippo_session(spec, assume_yes=assume_yes, zscore=zscore)
    else:
        raise ValueError(f"No test-set loader for dataset group {spec.dataset_group!r}")
    return torch.as_tensor(arrays["test_x"]).float(), torch.as_tensor(arrays["test_y"]).float()


def evaluate_robustness(
    result: Any,
    dataset_key: str,
    *,
    sigma: float = PAPER_SIGMA,
    eps: float = PAPER_EPS,
    steps: int = PAPER_STEPS,
    seed: int = 0,
    data: tuple[Any, Any] | None = None,
    zscore: bool = False,
    assume_yes: bool = False,
    predictions: bool = False,
) -> dict[str, Any]:
    """R² on the test set under clean input, Gaussian noise, and a PGD attack.

    The defaults are the paper's: i.i.d. Gaussian noise with standard deviation
    ``sigma = 0.75`` and a 10-step ℓ2 PGD attack with budget ``eps = 0.5`` on the
    neural input. The model and decoder are left unchanged.

    Parameters
    ----------
    result : TrainResult
        A finished motor run (``result.model`` and ``result.decoders``).
    dataset_key : str
        Dataset to evaluate (``"iw_j"``, ``"IW-J"``, ...).
    sigma : float, optional
        Gaussian noise standard deviation (paper: 0.75).
    eps : float, optional
        PGD ℓ2 budget (paper: 0.5).
    steps : int, optional
        PGD steps (paper: 10).
    seed : int, optional
        Noise seed.
    data : (x, y), optional
        Test bins ``(T, n_neurons)`` and labels ``(T, n_labels)``; loaded from the
        dataset with :func:`load_eval_data` when omitted.
    zscore : bool, optional
        Forwarded to :func:`load_eval_data` (match the training config).
    assume_yes : bool, optional
        Skip download confirmation prompts when loading data.
    predictions : bool, optional
        Also return the decoded behaviour under each condition (for
        :func:`acorn.viz.plot_robustness_traces`).

    Returns
    -------
    dict
        ``{"dataset", "clean", "gaussian", "pgd", "sigma", "eps", "steps"}`` where
        the three R² values are floats. The dict plugs into
        :func:`acorn.viz.plot_robustness`. With ``predictions=True`` it also holds
        ``"predictions"``: ``{"y", "clean", "gaussian", "pgd"}``, NumPy arrays of shape
        ``(n_bins, n_labels)`` with the ground truth and the decoded behaviour on the
        windows the R² is computed on, in time order.
    """
    key = normalize_dataset_key(dataset_key)
    model = getattr(result, "model", None)
    decoders = getattr(result, "decoders", None) or {}
    if model is None:
        raise ValueError("result has no model; evaluate a result returned by train_model")
    if key not in decoders:
        raise KeyError(f"no fitted decoder for {dataset_key!r}; available: {sorted(decoders)}")
    decoder = decoders[key]
    device = next(decoder.parameters()).device
    x, y = data if data is not None else load_eval_data(key, zscore=zscore, assume_yes=assume_yes)
    x = torch.as_tensor(x).float()
    y = torch.as_tensor(y).float()

    was_training = (model.training, decoder.training)
    grad_flags = [(p, p.requires_grad) for p in (*model.parameters(), *decoder.parameters())]
    gru = getattr(decoder, "gru", None)
    gru_dropout = gru.dropout if gru is not None else None
    try:
        model.eval()
        decoder.eval()
        with torch.no_grad():
            clean = float(decoder.score(model.transform(x.to(device), key), y, device))
        gaussian = float(
            score_under_gaussian_noise(
                model, decoder, x, y, float(sigma), session_key=key, device=device, seed=seed
            )
        )
        x_adv = l2_attack_eval(
            x.to(device),
            y.to(device),
            model,
            decoder,
            key,
            epsilon=float(eps),
            num_steps=steps,
            device=device,
        )
        with torch.no_grad():
            model.eval()
            decoder.eval()
            pgd = float(decoder.score(model.transform(x_adv, key), y, device))
            decoded = None
            if predictions:
                noisy = add_gaussian_noise(x, float(sigma), seed=seed)
                decoded = {}
                for name, inputs in (("clean", x), ("gaussian", noisy), ("pgd", x_adv)):
                    emb = model.transform(inputs.to(device), key)
                    pred, labels = decoder.forward_window(emb, y.to(device), device)
                    decoded[name] = pred.float().cpu().numpy()
                    decoded["y"] = labels.float().cpu().numpy()
    finally:
        for p, flag in grad_flags:
            p.requires_grad_(flag)
        if gru is not None:
            gru.dropout = gru_dropout
        model.train(was_training[0])
        decoder.train(was_training[1])
    out = {
        "dataset": key,
        "clean": clean,
        "gaussian": gaussian,
        "pgd": pgd,
        "sigma": float(sigma),
        "eps": float(eps),
        "steps": int(steps),
    }
    if predictions:
        out["predictions"] = decoded
    return out
