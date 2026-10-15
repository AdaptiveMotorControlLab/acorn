"""Train single-session ACORN with the ACORN-Multi settings on Perich RT-M 3, no z-score.

Single-dataset ACORN trained with the settings of perich_acorn_multi_no_zscore.py: only
dataset_keys differ. Compare it with the ACORN-Multi run using compare_runs.py.
The session is the one used by the demo notebook demo_perich_single.

Usage: python examples/perich_acorn_matched_rt_m_no_zscore.py [--output-dir DIR] [--seed N]

# HYPERS recipe=offset36_gru, no z-score
"""

from __future__ import annotations

from _common import maybe_save, output_dir_parser

from acorn import AdvConfig, TrainConfig, train_model


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=["perich_rt_m_3"],
        recipe="offset36_gru",
        enc_lr=1e-4,
        batch_size=2048,
        n_batch=10000,
        n_decoder_batches=2500,
        hidden_dim=512,
        embedding_dim=64,
        offset=4,
        time_offset=4,
        window=512,
        encoder_val_checkpoint=False,
        decoder_val_checkpoint=False,
        conditional="time_delta",
        decoder_adv="pgd",
        adv=AdvConfig(enabled=True, eps=0.5, style="time_bin"),
        device="auto",
        seed=args.seed,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
