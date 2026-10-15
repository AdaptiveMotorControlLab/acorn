"""Score a trained model under Gaussian input noise sigma.

Evaluation helper: it does not train, and running the file only prints this help.
After ``train_model``, call ``score_result_noise(result, x_by_key, y_by_key, grid)`` with a
``TrainResult``. Use ``PERICH_NOISE_GRID`` or ``HIPPO_NOISE_GRID`` from ``_common.py``. Paper
robustness test: sigma = 0.75 (Fig. 5, Fig. 10, Table 15).

Usage: python examples/eval_noise.py --help

# HYPERS none (evaluation helper, does not train)
# Perich grid 0.0-1.0 step 0.1 plus 0.75; hippocampus grid 0.0-0.5 step 0.05
"""

from __future__ import annotations

from acorn import TrainResult
from acorn.eval.noise import score_under_gaussian_noise


def score_result_noise(
    result: TrainResult, x_by_key: dict, y_by_key: dict, stds, *, n_repeats: int = 1
) -> dict:
    """Score each session under iid Gaussian noise."""
    decoder0 = next(iter(result.decoders.values()))
    device = next(decoder0.parameters()).device
    out = {}
    for key, decoder in result.decoders.items():
        out[key] = {}
        for std in stds:
            scores = [
                score_under_gaussian_noise(
                    result.model,
                    decoder,
                    x_by_key[key],
                    y_by_key[key],
                    std,
                    session_key=key,
                    device=device,
                    seed=i * int(std * 10 + 0.1),
                )
                for i in range(n_repeats)
            ]
            out[key][std] = float(sum(scores) / max(len(scores), 1))
    return out


def main(argv: list[str] | None = None) -> None:
    # Imported lazily: the scoring function above must stay importable without the sibling
    # ``_common`` module on ``sys.path``.
    from _common import help_parser

    parser = help_parser(__doc__)
    parser.add_argument("--grid", choices=("perich", "hippo"), default="perich")
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
