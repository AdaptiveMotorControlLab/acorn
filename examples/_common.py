"""Shared settings for the example scripts: dataset key lists, training settings and the
``--output-dir`` / ``--seed`` command-line options.

Not a script to run: ``python examples/_common.py`` only prints this help."""

from __future__ import annotations

import argparse

from acorn import AdvConfig
from acorn.data.groups.hippo import HIPPO_SPECS
from acorn.data.groups.perich import PERICH_SPECS

PERICH_KEYS = list(PERICH_SPECS)
HIPPO_KEYS = list(HIPPO_SPECS)
MACAQUE_KEYS = ["iw_j", "co_m", "rt_m", "pg_p"]
MACAQUE_TRAIN_KW = {
    "recipe": "offset36_gru",
    "enc_optimizer": "Adam",
    "enc_lr": 0.02,
    "enc_lr_decay": 0.1,
    "enc_grad_clip": 5.0,
    "batch_size": 1024,
    "n_decoder_batches": 2500,
    "hidden_dim": 256,
    "embedding_dim": 64,
    "offset": 4,
    "time_offset": 4,
    "window": 256,
    "encoder_val_checkpoint": True,
    "decoder_val_checkpoint": False,
    "decoder_adv": "off",
    "decoder_keep_best": True,
    "zscore": True,
    "adv": AdvConfig(enabled=True, eps=0.5, style="channel"),
    "device": "auto",
}
PERICH_TRAIN_KW = {
    **MACAQUE_TRAIN_KW,
    "adv": AdvConfig(enabled=True, eps=0.5, style="time_bin"),
}
SEQUENCE_KEYS = ["speech24", "nlp10", "nlp21", "speech45"]
SEQUENCE_PAPER_NAMES = {
    "speech24": "Speech24",
    "nlp10": "NLP10",
    "nlp21": "NLP21",
    "speech45": "Speech45",
}

PERICH_NOISE_GRID = [i / 10 for i in range(11)] + [0.75]
HIPPO_NOISE_GRID = [i / 20 for i in range(11)]


def _split_docstring(doc: str) -> tuple[str, str]:
    """Split a script docstring into its prose and its ``# HYPERS`` settings block."""
    text = doc or ""
    marker = "# HYPERS"
    prose, _, settings = text.partition(marker)
    # The "Usage:" line is redundant with argparse's own usage line.
    paragraphs = [p for p in prose.strip().split("\n\n") if not p.startswith("Usage:")]
    settings_lines = [line.lstrip("# ").rstrip() for line in settings.splitlines() if line.strip()]
    return "\n\n".join(paragraphs), "\n".join(settings_lines)


def _user_facing_description(description: str) -> str:
    """Argparse text: the prose of the docstring, not the ``# HYPERS`` comment block."""
    return _split_docstring(description)[0]


def help_parser(description: str) -> argparse.ArgumentParser:
    """Bare parser for evaluation helpers (no ``--output-dir``)."""
    return argparse.ArgumentParser(
        description=_user_facing_description(description),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def output_dir_parser(description: str) -> argparse.ArgumentParser:
    """Parser for training scripts: ``--output-dir`` and ``--seed``, docstring as help text."""
    prose, settings = _split_docstring(description)
    parser = argparse.ArgumentParser(
        description=prose,
        epilog=f"Settings of this script:\n{settings}" if settings else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="If set, write the run (checkpoint, metrics, plot data) to this directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Training seed (default 42). The paper averages over five seeds.",
    )
    return parser


def maybe_save(result, output_dir) -> None:
    if output_dir:
        from save_run import save_run

        save_run(result, output_dir)


def main(argv: list[str] | None = None) -> None:
    parser = output_dir_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
