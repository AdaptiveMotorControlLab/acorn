"""Train supervised ACORN-Multi on all 111 Perich sessions, clean decoder (paper Fig. 5, Fig. 10, Tables 14 to 16).

Behavior-guided encoder with the adversarial term on; the decoder is fitted on clean
embeddings (decoder_adv=off). Same model as perich_acorn_multi.py with a longer schedule.

Usage: python examples/perich_acorn_multi_supervised.py [--output-dir DIR] [--seed N]

# HYPERS recipe=offset36_gru, supervised
# hidden 256, time_bin, decoder_adv=off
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
        hidden_dim=256,
        embedding_dim=64,
        offset=4,
        time_offset=4,
        window=512,
        encoder_val_checkpoint=False,
        decoder_val_checkpoint=False,
        conditional="time_delta",
        decoder_adv="off",
        adv=AdvConfig(enabled=True, eps=0.5, style="time_bin"),
        device="auto",
        zscore=True,
        seed=args.seed,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
