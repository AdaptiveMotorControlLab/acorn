"""Train ACORN-RN (random-noise control) in its multi-session form on all 111 Perich sessions.

Random noise on the same l2 ball replaces the worst-case PGD perturbation, in the encoder
and in the decoder (one-shot noise). Paper control: Supplementary Note 2, Table 1.

Usage: python examples/perich_acorn_rn_multi.py [--output-dir DIR] [--seed N]

# HYPERS recipe=offset36_gru
# AdamW 1e-4, 512/64/4, normalize, 6-D, one-shot eps=0.5, decoder_adv=oneshot
# time_delta, 40000, batch 2048, window 512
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
        decoder_adv="oneshot",
        adv=AdvConfig(enabled=True, eps=0.5, style="oneshot"),
        device="auto",
        zscore=True,
        seed=args.seed,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
