"""Train ACORN-Multi on all 111 Perich sessions without spike z-score (paper Fig. 5, Fig. 10, Tables 14 to 16).

Supervised setting, decoder fitted on PGD embeddings, 40,000 encoder steps.

Usage: python examples/perich_acorn_multi_no_zscore.py [--output-dir DIR] [--seed N]

# HYPERS recipe=offset36_gru, no z-score
# AdamW 1e-4, 512/64/4, time_bin, decoder_adv=pgd, 40000, batch 2048, zscore=False
"""

from __future__ import annotations

from _common import PERICH_KEYS, maybe_save, output_dir_parser

from acorn import AdvConfig, TrainConfig, train_model


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=PERICH_KEYS,
        recipe="offset36_gru",
        enc_lr=1e-4,
        batch_size=2048,
        n_batch=40000,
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
