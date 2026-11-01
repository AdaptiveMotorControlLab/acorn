"""Language-model rescoring of a saved language run, with the pre-LM error rates alongside.

Reads a run directory written by ``run.py run <language id> --output-dir``. First prints the
pre-LM scores stored in its ``metrics.json`` (greedy CTC decoding: CER for handwriting, PER for
speech; no Docker needed), then rescores the run's saved logits with the language model through
``acorn.lm.rescore_export`` and prints the post-LM metrics. The rescoring step needs Docker.

    python examples/reproduction/lm.py runs/nlp21-acorn [--yes] [--session-key KEY]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from acorn.lm import rescore_export


def pre_lm(run_dir: str | Path) -> dict[str, Any]:
    """Pre-LM scores stored in the run's ``metrics.json``: per dataset and their mean."""
    path = Path(run_dir) / "metrics.json"
    if not path.is_file():
        raise SystemExit(f"{path} not found: pass a run saved by `run.py run --output-dir`.")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if "cer_mean" not in metrics:
        raise SystemExit(f"{run_dir} is not a language run (no CER in its metrics.json).")
    return {
        "per_dataset": dict(metrics.get("per_dataset") or {}),
        "cer_mean": metrics.get("cer_mean"),
    }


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


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dir", type=Path, help="saved language run (metrics + logits export)")
    parser.add_argument("--yes", action="store_true", help="skip confirmation prompts")
    parser.add_argument("--session-key", default=None, help="rescore only this session")
    parser.add_argument("--host-ram-bytes", type=int, default=None, help="override detected RAM")
    parser.add_argument(
        "--detach-punct", action="store_true", help="split punctuation into its own words (WER)"
    )
    args = parser.parse_args(argv)

    before = pre_lm(args.run_dir)
    print("Pre-LM (greedy CTC):", json.dumps(before, indent=2, default=str))
    after = rescore(
        args.run_dir,
        assume_yes=args.yes,
        session_key=args.session_key,
        host_ram_bytes=args.host_ram_bytes,
        detach_punct=args.detach_punct,
    )
    print("Post-LM:", json.dumps(after, indent=2, default=str))
    return {"pre_lm": before, "post_lm": after}


if __name__ == "__main__":
    main()
