"""Console entry point for ``acorn`` and the repo-root ``run.py`` wrapper."""

from __future__ import annotations

from acorn.runners.multi_session import train_model
from acorn.train.config import build_parser, config_from_cli, set_seed


def main() -> None:
    """Parse CLI args, seed RNGs, and run :func:`acorn.runners.multi_session.train_model`."""
    cli = build_parser().parse_args()
    set_seed(cli.seed)
    config = config_from_cli(cli)
    train_model(config)


if __name__ == "__main__":
    main()
