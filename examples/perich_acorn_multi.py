"""Train ACORN-Multi on all 111 Perich sessions (paper Fig. 5, Fig. 10, Tables 14 to 16).

One encoder trained jointly on every session (supervised setting), with the macaque
training settings shared through _common.PERICH_TRAIN_KW.

Usage: python examples/perich_acorn_multi.py [--output-dir DIR] [--seed N]
"""

from __future__ import annotations

from _common import PERICH_KEYS, PERICH_TRAIN_KW, maybe_save, output_dir_parser

from acorn import TrainConfig, train_model


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=PERICH_KEYS,
        n_batch=10000,
        seed=args.seed,
        **PERICH_TRAIN_KW,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
