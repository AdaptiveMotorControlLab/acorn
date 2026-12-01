"""Atomic writes for on-disk ``.npz`` caches."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np


def save_npz_atomic(path: str | os.PathLike[str], **arrays: Any) -> None:
    """Write ``arrays`` to ``path`` via a temp file and ``os.replace``.

    Readers never see a half-written cache file, even when two jobs race.
    The temp file is written through an open handle so numpy does not append ``.npz``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
