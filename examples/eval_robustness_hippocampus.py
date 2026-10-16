"""Beyond the paper: robustness of a rat hippocampus model (Gaussian noise, PGD attack).

Evaluation helper: it does not train, and running the file only prints this help.
After ``train_model``, call ``robustness_hippocampus(result, x_by_key, y_by_key, mlp=...)`` with
a ``TrainResult``. The settings of the clean time-only models use hidden width 32.

Usage: python examples/eval_robustness_hippocampus.py --help

# HYPERS none (evaluation helper, does not train)
# Gaussian noise grid and 10-step PGD attack, epsilon = 0.5
"""

from __future__ import annotations

from _common import HIPPO_NOISE_GRID, help_parser
from eval_adv import score_result_adv
from eval_noise import score_result_noise

from acorn import TrainResult

HIPPO_CLEAN_TIME = {"hidden_dim": 32, "embedding_dim": 64, "offset": 1}


def robustness_hippocampus(
    result: TrainResult, x_by_key, y_by_key, *, mlp: bool = False, noise_repeats: int = 20
) -> dict:
    return {
        "mlp": mlp,
        "noise": score_result_noise(
            result,
            x_by_key,
            y_by_key,
            HIPPO_NOISE_GRID,
            n_repeats=noise_repeats,
            seed_schedule="hippo_single",
        ),
        "adv": score_result_adv(result, x_by_key, y_by_key, epsilon=0.5),
        "clean_time_hypers": HIPPO_CLEAN_TIME,
    }


def main(argv: list[str] | None = None) -> None:
    parser = help_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
