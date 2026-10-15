"""Post-LM scores: rescore a saved language run with the language model (paper Fig. 2, Table 12).

Evaluation helper: it does not train, and running the file only prints this help.
After saving a run of a language script, call ``rescore(export_dir)`` with the saved
directory. Needs Docker; see the language decoding guide in the docs.

Usage: python examples/eval_post_lm_language.py --help

# HYPERS none (evaluation helper, does not train)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from _common import help_parser

from acorn.lm import rescore_export


def rescore(
    export_dir: str | Path,
    *,
    assume_yes: bool = False,
    session_key: str | None = None,
    host_ram_bytes: int | None = None,
    detach_punct: bool = False,
) -> dict[str, Any]:
    """Wrap ``acorn.lm.rescore_export``."""
    return rescore_export(
        export_dir,
        assume_yes=assume_yes,
        session_key=session_key,
        host_ram_bytes=host_ram_bytes,
        detach_punct=detach_punct,
    )


def main(argv: list[str] | None = None) -> None:
    parser = help_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
