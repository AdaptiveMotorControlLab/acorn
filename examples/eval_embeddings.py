"""Collect the per-session embeddings of a trained model.

Evaluation helper: it does not train, and running the file only prints this help.
After ``train_model``, call ``embeddings_from_result(result, x_by_key)`` with a ``TrainResult``.

Usage: python examples/eval_embeddings.py --help

# HYPERS none (evaluation helper, does not train)
"""

from __future__ import annotations

import torch
from _common import help_parser

from acorn import TrainResult


def embeddings_from_result(result: TrainResult, x_by_key: dict) -> dict[str, torch.Tensor]:
    out = {}
    for key, x in x_by_key.items():
        out[key] = result.model.transform(x, key)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = help_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
