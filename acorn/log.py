"""Library logging. Silent unless the user configures a handler or verbosity.

The ``acorn`` logger has a ``NullHandler`` so ``import acorn`` does not emit
"No handler found". This module does not call ``logging.basicConfig``.
"""

from __future__ import annotations

import logging

from tqdm import tqdm as _tqdm
from tqdm import trange as _trange

_LEVEL_NAMES = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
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


def set_verbosity(level: int | str) -> None:
    """Set the ``acorn`` logger level (``"INFO"`` / ``"WARNING"`` / int)."""
    if isinstance(level, str):
        key = level.strip().upper()
        if key not in _LEVEL_NAMES:
            raise ValueError(f"Unknown log level {level!r}. Use INFO, WARNING, DEBUG, ERROR.")
        resolved = _LEVEL_NAMES[key]
    else:
        resolved = int(level)
    _PACKAGE_LOGGER.setLevel(resolved)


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


def tqdm(*args, **kwargs):
    """``tqdm.tqdm``, disabled when the ``acorn`` logger is above INFO."""
    if "disable" not in kwargs:
        kwargs["disable"] = not _PACKAGE_LOGGER.isEnabledFor(logging.INFO)
    return _tqdm(*args, **kwargs)


def trange(*args, **kwargs):
    """``tqdm.trange``, disabled when the ``acorn`` logger is above INFO."""
    if "disable" not in kwargs:
        kwargs["disable"] = not _PACKAGE_LOGGER.isEnabledFor(logging.INFO)
    return _trange(*args, **kwargs)


__all__ = ["ensure_console_logging", "get_logger", "set_verbosity", "tqdm", "trange"]
