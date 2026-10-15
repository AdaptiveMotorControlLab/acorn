"""Beyond the paper: single-dataset ACORN on one rat hippocampus recording, with spike z-score.

Single-dataset ACORN trained with the settings of hippocampus_acorn_multi_zscore.py: only
dataset_keys differ. Compare it with the ACORN-Multi run using compare_runs.py.
Beyond the paper: rat hippocampus (CEBRA's benchmark; no figure or table of the paper).

Usage: python examples/hippocampus_acorn_matched_zscore.py [--output-dir DIR] [--seed N]
"""

from __future__ import annotations

from _common import maybe_save, output_dir_parser

from acorn import AdvConfig, TrainConfig, train_model


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=["hippo_achilles"],
        recipe="offset36_gru",
        enc_lr=1e-4,
        batch_size=2048,
        n_batch=20000,
        n_decoder_batches=2500,
        hidden_dim=64,
        embedding_dim=64,
        offset=1,
        time_offset=1,
        window=512,
        encoder_val_checkpoint=False,
        decoder_val_checkpoint=False,
        conditional="time_delta",
        decoder_adv="pgd",
        adv=AdvConfig(enabled=True, eps=0.5, style="channel"),
        device="auto",
        zscore=True,
        seed=args.seed,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
