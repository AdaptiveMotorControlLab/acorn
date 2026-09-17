"""Collect per-session embeddings from a TrainResult.

Does not train. After ``train_model``, call
``embeddings_from_result(result, x_by_key)`` with a ``TrainResult``.

# HYPERS source=embeddings_plot.py / multi_embedding_script.py
"""

from __future__ import annotations

import torch

from acorn import TrainResult
from examples._common import help_parser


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
