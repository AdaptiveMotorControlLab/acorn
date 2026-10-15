"""Beyond the paper: single-dataset ACORN on a rat hippocampus recording, no z-score.

Identical to hippocampus_acorn.py: z-score is off unless zscore=True, so this file is kept
only for its name.
Trains on the rat Achilles recording (key hippo_achilles).
Beyond the paper: rat hippocampus (CEBRA's benchmark; no figure or table of the paper).

Usage: python examples/hippocampus_acorn_no_zscore.py [--output-dir DIR] [--seed N]

# HYPERS recipe=offset36_cebra, no z-score
# GRU 64/64/1, decoder_adv=pgd, zscore=False
"""

from __future__ import annotations

from _common import maybe_save, output_dir_parser

from acorn import AdvConfig, TrainConfig, train_model


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=["hippo_achilles"],
        recipe="offset36_cebra",
        enc_lr=3e-4,
        batch_size=2048,
        n_batch=2500,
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
        adv=AdvConfig(enabled=True, eps=0.5, style="time_bin"),
        device="auto",
        seed=args.seed,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
