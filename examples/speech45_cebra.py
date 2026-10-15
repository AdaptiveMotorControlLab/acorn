"""Train CEBRA (ACORN without the adversarial term) on Speech45 (paper Fig. 2, Fig. 3, Table 12).

The baseline bars of the paper: same encoder, decoder and schedule as speech45_acorn.py, with
the adversarial term disabled.

Usage: python examples/speech45_cebra.py [--output-dir DIR] [--seed N]

# HYPERS recipe=offset36_ctc
# n_batch 20000, batch 16, hidden 1024, layers 5, bidir True, offset 4
# kernel 32, stride 4, cont_batch 1024, enc_lr 0.02, style=channel eps=0.8 enabled=False (adversarial term off = CEBRA)
"""

from __future__ import annotations

from _common import maybe_save, output_dir_parser

from acorn import AdvConfig, SequenceTrainConfig, TrainResult, train_model


def train(args) -> TrainResult:
    cfg = SequenceTrainConfig(
        dataset_keys=["speech45"],
        recipe="offset36_ctc",
        n_batch=20000,
        batch_size=16,
        hidden=1024,
        layers=5,
        bidir=True,
        offset=4,
        kernel=32,
        stride=4,
        cont_batch=1024,
        enc_lr=0.02,
        adv=AdvConfig(enabled=False, eps=0.8, style="channel"),
        device="auto",
        seed=args.seed,
    )
    return train_model(cfg)


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    result = train(args)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
