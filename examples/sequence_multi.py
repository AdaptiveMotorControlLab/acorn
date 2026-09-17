"""Sequence CTC multi-session.

# HYPERS recipe=offset36_ctc source=speech_gru_cebra
"""

from __future__ import annotations

from acorn import SequenceTrainConfig, train_model
from examples._common import maybe_save, output_dir_parser


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = SequenceTrainConfig(
        dataset_keys=["nlp21", "nlp10"],
        recipe="offset36_ctc",
        device="auto",
        seed=args.seed,
    )
    result = train_model(cfg)
    maybe_save(result, args.output_dir)


if __name__ == "__main__":
    main()
