"""Pre-LM error rates of a language model (greedy CTC decoding; paper Fig. 2, Table 12).

Evaluation helper: it does not train, and running the file only prints this help.
After ``train_model``, call ``evaluate(result)`` with a ``TrainResult``. It returns the
per-dataset scores and the mean already stored in ``result.metrics`` (CER for handwriting, PER
for speech, before the language model).

Usage: python examples/eval_pre_lm_language.py --help

# HYPERS none (evaluation helper, does not train)
"""

from __future__ import annotations

from _common import help_parser

from acorn import TrainResult


def evaluate(result: TrainResult) -> dict:
    """Greedy CER already stored on ``result.metrics``."""
    metrics = result.metrics or {}
    return {
        "per_dataset": dict(metrics.get("per_dataset") or {}),
        "cer_mean": metrics.get("cer_mean"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = help_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
