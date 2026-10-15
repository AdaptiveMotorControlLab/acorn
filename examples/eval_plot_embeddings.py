"""Build a plot-ready payload (embeddings and labels) from a trained model.

Evaluation helper: it does not train, and running the file only prints this help.
After ``train_model``, call ``plot_payload(result, x_by_key, y_by_key)`` with a ``TrainResult``.
Nothing is written to disk.

Usage: python examples/eval_plot_embeddings.py --help

# HYPERS none (evaluation helper, does not train)
"""

from __future__ import annotations

from _common import help_parser
from eval_embeddings import embeddings_from_result

from acorn import TrainResult


def plot_payload(result: TrainResult, x_by_key: dict, y_by_key: dict) -> dict:
    embs = embeddings_from_result(result, x_by_key)
    return {"embeddings": embs, "labels": y_by_key}


def main(argv: list[str] | None = None) -> None:
    parser = help_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
