"""Robustness of a Perich model: Gaussian noise and PGD attack (paper Fig. 5, Fig. 10).

Evaluation helper: it does not train, and running the file only prints this help.
After ``train_model``, call ``robustness_perich(result, x_by_key, y_by_key, mlp=...)`` with a
``TrainResult``. Pass ``mlp=True`` when the decoder is the MLP of the self-supervised setting.
The settings of the clean self-supervised models are 16/8/1.

Usage: python examples/eval_robustness_perich.py --help

# HYPERS none (evaluation helper, does not train)
# Gaussian noise grid and 10-step PGD attack, epsilon = 0.5
"""

from __future__ import annotations

from _common import PERICH_NOISE_GRID, help_parser
from eval_adv import score_result_adv
from eval_noise import score_result_noise

from acorn import TrainResult

PERICH_CLEAN_TIME = {"hidden_dim": 16, "embedding_dim": 8, "offset": 1}


def robustness_perich(
    result: TrainResult, x_by_key, y_by_key, *, mlp: bool = False, noise_repeats: int = 20
) -> dict:
    """Run noise + adv eval. Pass ``mlp=True`` for the MLP decoder."""
    return {
        "mlp": mlp,
        "noise": score_result_noise(
            result,
            x_by_key,
            y_by_key,
            PERICH_NOISE_GRID,
            n_repeats=noise_repeats,
            seed_schedule="perich_single",
        ),
        "adv": score_result_adv(result, x_by_key, y_by_key, epsilon=0.5),
        "clean_time_hypers": PERICH_CLEAN_TIME,
    }


def main(argv: list[str] | None = None) -> None:
    parser = help_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
