"""Embedding consistency across sessions (paper "Embedding consistency" analysis).

Evaluation helper: it does not train, and running the file only prints this help.
Call ``consistency_from_result(embeddings, labels, points=3000)`` with per-session embedding
lists from a ``TrainResult`` (never stacked; for the rat hippocampus data the label is the first
column, ``y[:, 0]``). ``consistency_from_pickles`` only loads saved embeddings of the other
models for an overlay; it does not score.

Usage: python examples/eval_consistency.py [--points N]

# HYPERS none (evaluation helper, does not train); points 3000
"""

from __future__ import annotations

import pickle
from pathlib import Path

from _common import help_parser

from acorn import TrainResult
from acorn.eval.consistency import session_consistency_score

__all__ = ["TrainResult", "consistency_from_pickles", "consistency_from_result"]


def consistency_from_result(embeddings: list, labels: list, *, points: int = 3000, ids=None):
    label0 = [lab[:, 0] if hasattr(lab, "ndim") and lab.ndim > 1 else lab for lab in labels]
    return session_consistency_score(embeddings, label0, dataset_ids=ids, points=points)


def consistency_from_pickles(paths: dict[str, str], *, points: int = 3000):
    """Overlay precomputed embeddings (POYOP / S5 / LFADS pickles)."""
    loaded = {name: pickle.loads(Path(path).read_bytes()) for name, path in paths.items()}
    return loaded, points


def main(argv: list[str] | None = None) -> None:
    parser = help_parser(__doc__)
    parser.add_argument("--points", type=int, default=3000)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
