"""Train ACORN on the macaque RT-M motor dataset (paper Fig. 4, Table 13).

ACORN is trained on the first recording session only. The test trials of that session form
the seen-day test set; all later sessions form the unseen-day test sets (R2, no recalibration).

Usage: python examples/macaque_rtm_acorn.py [--output-dir DIR] [--seed N]
"""

from __future__ import annotations

from _common import MACAQUE_TRAIN_KW, maybe_save, output_dir_parser

from acorn import TrainConfig, train_model


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=["rt_m"],
        n_batch=2500,
        seed=args.seed,
        **MACAQUE_TRAIN_KW,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
