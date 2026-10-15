"""Train ACORN on macaque IW-J with the library defaults (not the paper settings).

Smallest end-to-end run: it passes no overlay to TrainConfig, so it is a starting point
rather than a reproduction (see macaque_iwj_acorn.py for the paper settings). The corpus is
several GB and the y/N download prompt is not skipped; set ACORN_DOWNLOAD_YES=1 to run
non-interactively.

Usage: python examples/macaque_iwj_acorn_defaults.py [--output-dir DIR] [--seed N]
"""

from __future__ import annotations

from _common import maybe_save, output_dir_parser

from acorn import TrainConfig, train_model
from acorn.data.download import DownloadDeclined, DryadDownloadError


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=["iw_j"],
        device="auto",
        seed=args.seed,
    )
    try:
        result = train_model(cfg)
    except (DownloadDeclined, DryadDownloadError) as exc:
        print(exc)
        raise SystemExit(1) from None
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
