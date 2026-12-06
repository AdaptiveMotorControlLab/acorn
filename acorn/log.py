"""Library logging. Silent unless the user configures a handler or verbosity.

The ``acorn`` logger has a ``NullHandler`` so ``import acorn`` does not emit
"No handler found". This module does not call ``logging.basicConfig``.
"""

from __future__ import annotations

import logging
import sys

from tqdm import tqdm as _tqdm
from tqdm import trange as _trange

# Between INFO and WARNING: progress bars and warnings, but none of the per-step INFO lines.
PROGRESS = 25
logging.addLevelName(PROGRESS, "PROGRESS")

_LEVEL_NAMES = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "PROGRESS": PROGRESS,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "NOTSET": logging.NOTSET,
}

_PACKAGE_LOGGER = logging.getLogger("acorn")
if not any(isinstance(handler, logging.NullHandler) for handler in _PACKAGE_LOGGER.handlers):
    _PACKAGE_LOGGER.addHandler(logging.NullHandler())


def get_logger(name: str | None = None) -> logging.Logger:
    """Return ``logging.getLogger(name)`` after installing the package NullHandler.

    Pass ``__name__`` from library modules. ``None`` returns the ``acorn`` logger.
    """
    if name is None:
        return _PACKAGE_LOGGER
    return logging.getLogger(name)


class _Verbosity:
    """What ``set_verbosity`` returns. In a ``with`` block it restores the previous level."""

    def __init__(self, previous: int) -> None:
        self._previous = previous

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        _PACKAGE_LOGGER.setLevel(self._previous)


def set_verbosity(level: int | str) -> _Verbosity:
    """Set the ``acorn`` logger level (``"INFO"`` / ``"PROGRESS"`` / ``"WARNING"`` / int).

    ``"PROGRESS"`` keeps the training progress bars and warnings and drops the per-step
    INFO lines (a clean setting for notebooks); ``"INFO"`` adds those lines, and
    ``"WARNING"`` turns the progress bars off as well.

    Used as ``with acorn.set_verbosity("PROGRESS"):``, the level holds only inside the block.
    """
    if isinstance(level, str):
        key = level.strip().upper()
        if key not in _LEVEL_NAMES:
            raise ValueError(f"Unknown log level {level!r}. Use INFO, WARNING, DEBUG, ERROR.")
        resolved = _LEVEL_NAMES[key]
    else:
        resolved = int(level)
    previous = _PACKAGE_LOGGER.level
    _PACKAGE_LOGGER.setLevel(resolved)
    return _Verbosity(previous)


def ensure_console_logging(level: int | str | None = None) -> None:
    """Attach a stderr handler."""
    if level is not None:
        set_verbosity(level)
    elif _PACKAGE_LOGGER.level == logging.NOTSET:
        set_verbosity("INFO")
    if any(type(handler) is logging.StreamHandler for handler in _PACKAGE_LOGGER.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    _PACKAGE_LOGGER.addHandler(handler)


def _in_jupyter() -> bool:
    """True inside a Jupyter or Colab kernel, whose output streams cannot move the cursor."""
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython is not None else None
    return getattr(shell, "kernel", None) is not None


def _bar_is_open() -> bool:
    return any(not bar.disable for bar in list(getattr(_tqdm, "_instances", ())))


def _bar_defaults(kwargs: dict) -> dict:
    """Apply the package defaults to the keyword arguments of a new progress bar.

    Bars are off above ``PROGRESS``. In Jupyter only the outermost bar is drawn (a nested bar
    would print a new line on every update) and bars redraw at most once a second, so a saved
    notebook keeps one short progress line per phase instead of thousands of frames.
    """
    kwargs = dict(kwargs)
    jupyter = _in_jupyter()
    if "disable" not in kwargs:
        kwargs["disable"] = not _PACKAGE_LOGGER.isEnabledFor(PROGRESS) or (
            jupyter and _bar_is_open()
        )
    if jupyter:
        kwargs.setdefault("mininterval", 1.0)
    return kwargs


def tqdm(*args, **kwargs):
    """``tqdm.tqdm``, disabled when the ``acorn`` logger is above PROGRESS."""
    return _tqdm(*args, **_bar_defaults(kwargs))


def trange(*args, **kwargs):
    """``tqdm.trange``, disabled when the ``acorn`` logger is above PROGRESS."""
    return _trange(*args, **_bar_defaults(kwargs))


__all__ = ["ensure_console_logging", "get_logger", "set_verbosity", "tqdm", "trange"]
