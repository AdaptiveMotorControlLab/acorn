"""Per-session scores of a Perich ACORN or ACORN-Multi model.

Evaluation helper: it does not train, and running the file only prints this help.
After ``train_model``, call ``session_details(result)`` with a ``TrainResult``.

Usage: python examples/eval_details_perich.py --help

# HYPERS none (evaluation helper, does not train)
"""

from __future__ import annotations

from _common import help_parser

from acorn import TrainResult


def session_details(result: TrainResult) -> dict:
    return dict(result.metrics.get("per_dataset") or {})


def main(argv: list[str] | None = None) -> None:
    parser = help_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
