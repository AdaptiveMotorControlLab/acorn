"""Beyond the paper: robustness of a rat hippocampus ACORN-Multi model.

Evaluation helper: it does not train, and running the file only prints this help.
After ``train_model``, call ``robustness_hippocampus_multi(result, x_by_key, y_by_key)`` with a
``TrainResult``.

Usage: python examples/eval_robustness_hippocampus_multi.py --help

# HYPERS none (evaluation helper, does not train)
"""

from __future__ import annotations

from _common import HIPPO_NOISE_GRID, help_parser
from eval_adv import score_result_adv
from eval_noise import score_result_noise

from acorn import TrainResult


def robustness_hippocampus_multi(
    result: TrainResult, x_by_key, y_by_key, *, noise_repeats: int = 20
) -> dict:
    return {
        "noise": score_result_noise(
            result,
            x_by_key,
            y_by_key,
            HIPPO_NOISE_GRID,
            n_repeats=noise_repeats,
            seed_schedule="hippo_multi",
        ),
        "adv": score_result_adv(result, x_by_key, y_by_key, epsilon=0.5),
    }


def main(argv: list[str] | None = None) -> None:
    parser = help_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
