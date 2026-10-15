"""Train single-session ACORN on a Perich reaching session (paper Fig. 5, Fig. 10, Tables 14 to 16).

Supervised setting (behavior-guided positives), adversarial encoder, decoder fitted on PGD
embeddings. Uses the offset36_cebra recipe (CEBRA's fit loop).
Trains on one Perich session (CO-C 1, key perich_co_c_1); change dataset_keys to run
another of the 111 sessions.

Usage: python examples/perich_acorn.py [--output-dir DIR] [--seed N]

# HYPERS recipe=offset36_cebra, supervised, adversarial encoder
# Adam 3e-4 wd 0, 512/64/4, 2500, decoder_adv=pgd, batch 2048
"""

from __future__ import annotations

from _common import maybe_save, output_dir_parser

from acorn import AdvConfig, TrainConfig, train_model


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = TrainConfig(
        dataset_keys=["perich_co_c_1"],
        recipe="offset36_cebra",
        enc_lr=3e-4,
        batch_size=2048,
        n_batch=2500,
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
