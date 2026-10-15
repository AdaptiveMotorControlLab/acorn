"""Save and load run directories. Thin shim over :mod:`acorn.io`.

Kept so example scripts can keep ``from save_run import save_run``.
"""

from __future__ import annotations

import argparse

from acorn.io import PLOT_DATA_DIRNAME, load_checkpoint, load_run, save_day_npz, save_run

__all__ = ["PLOT_DATA_DIRNAME", "load_checkpoint", "load_run", "save_day_npz", "save_run"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Unused on the CLI; call save_run(result, path) from a training example.",
    )
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
