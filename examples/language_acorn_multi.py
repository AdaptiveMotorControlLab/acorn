"""Train ACORN-Multi on the four language datasets (paper Fig. 2, Table 12).

One encoder trained jointly on Speech24, NLP10, NLP21 and Speech45 (per-dataset input
projection and decoder). Post-LM scores: eval_post_lm_language.py.

Usage: python examples/language_acorn_multi.py [--output-dir DIR] [--seed N]

# HYPERS recipe=offset36_ctc
# SEQUENCE_KEYS (all four language datasets), n_batch 20000, batch 16, hidden 1024,
# layers 5, bidir True, offset 4, kernel 32, stride 4, cont_batch 1024, enc_lr 0.02,
# style=channel eps=0.8
"""

from __future__ import annotations

from _common import SEQUENCE_KEYS, maybe_save, output_dir_parser

from acorn import AdvConfig, SequenceTrainConfig, TrainResult, train_model


def train(args) -> TrainResult:
    cfg = SequenceTrainConfig(
        dataset_keys=SEQUENCE_KEYS,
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
        adv=AdvConfig(enabled=True, eps=0.8, style="channel"),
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
