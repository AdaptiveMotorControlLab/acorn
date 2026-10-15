"""Train single-session ACORN with the ACORN-Multi settings on Perich RT-M 3 (2,500 steps).

Single-dataset ACORN trained with the settings of perich_acorn_multi.py: only dataset_keys
and the step count differ. Compare it with the ACORN-Multi run using compare_runs.py.
The session is the one used by the demo notebook demo_perich_single.

Usage: python examples/perich_acorn_matched_rt_m.py [--output-dir DIR] [--seed N]
"""

from __future__ import annotations

from _common import PERICH_TRAIN_KW, maybe_save, output_dir_parser

from acorn import TrainConfig, train_model


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=["perich_rt_m_3"],
        n_batch=2500,
        seed=args.seed,
        **PERICH_TRAIN_KW,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
