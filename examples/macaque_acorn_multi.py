"""Train ACORN-Multi on the four macaque motor datasets (paper Fig. 4F, Table 13).

One encoder is trained jointly on the first session of IW-J, CO-M, RT-M and PG-P (a
per-dataset input projection and GRU decoder each). Reports R2 on the seen-day and
unseen-day test sets of every dataset.

Usage: python examples/macaque_acorn_multi.py [--output-dir DIR] [--seed N]
"""

from __future__ import annotations

from _common import MACAQUE_KEYS, MACAQUE_TRAIN_KW, maybe_save, output_dir_parser

from acorn import TrainConfig, train_model


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=MACAQUE_KEYS,
        n_batch=10000,
        seed=args.seed,
        **MACAQUE_TRAIN_KW,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
