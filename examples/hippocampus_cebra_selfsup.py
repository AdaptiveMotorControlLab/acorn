"""Beyond the paper: self-supervised CEBRA on a rat hippocampus recording.

Time-contrastive clean encoder (hidden width 32), MLP decoder on the frozen embeddings.
Trains on the rat Achilles recording (key hippo_achilles).
Beyond the paper: rat hippocampus (CEBRA's benchmark; no figure or table of the paper).

Usage: python examples/hippocampus_cebra_selfsup.py [--output-dir DIR] [--seed N]

# HYPERS recipe=offset36_cebra, self-supervised (time-contrastive), adversarial term off
# hidden 32, conditional=time, mlp decoder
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
        n_batch=5000,
        hidden_dim=32,
        embedding_dim=64,
        offset=1,
        time_offset=1,
        window=512,
        encoder_val_checkpoint=False,
        decoder_val_checkpoint=False,
        conditional="time",
        decoder_adv="off",
        mlp_decoder=True,
        adv=AdvConfig(enabled=False, eps=0.5, style="time_bin"),
        device="auto",
        seed=args.seed,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
