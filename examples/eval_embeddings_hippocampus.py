"""Beyond the paper: per-recording embeddings of a rat hippocampus ACORN-Multi model.

Evaluation helper: it does not train, and running the file only prints this help.
Thin wrapper of ``eval_embeddings.embeddings_from_result``; call it with a ``TrainResult``
and the recordings' inputs.

Usage: python examples/eval_embeddings_hippocampus.py --help

# HYPERS none (evaluation helper, does not train)
"""

from __future__ import annotations

from _common import help_parser
from eval_embeddings import embeddings_from_result

from acorn import TrainResult

__all__ = ["TrainResult", "embeddings_from_result"]


def main(argv: list[str] | None = None) -> None:
    parser = help_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
