"""Beyond the paper: per-recording scores of a rat hippocampus model.

Evaluation helper: it does not train, and running the file only prints this help.
After ``train_model``, call ``session_details(result)`` with a ``TrainResult``.

Usage: python examples/eval_details_hippocampus.py --help

# HYPERS none (evaluation helper, does not train)
"""

from __future__ import annotations

from _common import help_parser
from eval_details_perich import session_details

from acorn import TrainResult

__all__ = ["TrainResult", "session_details"]


def main(argv: list[str] | None = None) -> None:
    parser = help_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
