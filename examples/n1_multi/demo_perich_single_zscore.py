from __future__ import annotations

from acorn import TrainConfig, train_model
from examples._common import PERICH_TRAIN_KW, maybe_save, output_dir_parser


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser("")
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=["perich_m_rt_3"],
        n_batch=2500,
        seed=args.seed,
        **PERICH_TRAIN_KW,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
