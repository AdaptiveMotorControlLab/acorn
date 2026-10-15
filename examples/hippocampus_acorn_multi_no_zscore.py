"""Beyond the paper: ACORN-Multi on the four rat hippocampus recordings, no z-score.

Identical to hippocampus_acorn_multi.py (z-score is off unless zscore=True).
Four rat recordings, one shared encoder with a per-recording input projection.
Beyond the paper: rat hippocampus (CEBRA's benchmark; no figure or table of the paper).

Usage: python examples/hippocampus_acorn_multi_no_zscore.py [--output-dir DIR] [--seed N]
"""

from __future__ import annotations

from _common import HIPPO_KEYS, maybe_save, output_dir_parser

from acorn import AdvConfig, TrainConfig, train_model


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=HIPPO_KEYS,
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
        seed=args.seed,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
