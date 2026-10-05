"""Macaque multi-session (jango, mihili_co, mihili_rt, pop)."""

from __future__ import annotations

from acorn import TrainConfig, train_model
from examples._common import MACAQUE_KEYS, MACAQUE_TRAIN_KW, maybe_save, output_dir_parser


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
