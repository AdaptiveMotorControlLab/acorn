"""Dataset-key normalization and the legacy alias map (single source of truth).

Canonical dataset keys are lowercase snake_case versions of the paper names
(``iw_j``, ``co_m``, ``rt_m``, ``pg_p``, ``nlp21``, ``perich_co_c_1``, ...).
Every lookup in the package goes through :func:`normalize_dataset_key`, so a
key can be written as a canonical key (``iw_j``), a paper name (``IW-J``,
``CO-C 1``, ``NLP21``), or a legacy key from older releases (``jango``,
``perich_c_co_1``).

This module has no dependencies on the rest of the package so that the model
and I/O layers can import it freely.
"""

from __future__ import annotations

import re

#: Legacy single-token keys from earlier releases and their canonical key.
LEGACY_DATASET_KEYS: dict[str, str] = {
    "jango": "iw_j",
    "mihili_co": "co_m",
    "mihili_rt": "rt_m",
    "pop": "pg_p",
}

# Legacy Perich keys were ``perich_<subject>_<task>_<n>`` (``perich_c_co_1``);
# canonical keys follow the paper's TASK-SUBJECT order (``perich_co_c_1``).
_LEGACY_PERICH = re.compile(r"^perich_(?P<subject>[cjtm])_(?P<task>co|rt)_(?P<n>\d+)$")
# Display form of a Perich session, e.g. ``CO-C 1`` (after lower-casing: ``co_c 1``).
_PERICH_DISPLAY = re.compile(r"^(?P<task>co|rt)_(?P<subject>[cjtm])\s+(?P<n>\d+)$")


def normalize_dataset_key(key: str) -> str:
    """Return the canonical dataset key for ``key``.

    The input is stripped, lower-cased, and ``-`` is replaced by ``_``. Legacy
    keys are then mapped to their canonical form. The result is not checked
    against a registry; unknown keys come back normalized but otherwise
    unchanged.

    Examples
    --------
    >>> normalize_dataset_key("IW-J")
    'iw_j'
    >>> normalize_dataset_key("jango")
    'iw_j'
    >>> normalize_dataset_key("NLP21")
    'nlp21'
    >>> normalize_dataset_key("perich_c_co_1")
    'perich_co_c_1'
    >>> normalize_dataset_key("CO-C 1")
    'perich_co_c_1'
    """
    text = key.strip().lower().replace("-", "_")
    match = _PERICH_DISPLAY.match(text)
    if match:
        return f"perich_{match['task']}_{match['subject']}_{match['n']}"
    match = _LEGACY_PERICH.match(text)
    if match:
        return f"perich_{match['task']}_{match['subject']}_{match['n']}"
    return LEGACY_DATASET_KEYS.get(text, text)


def is_legacy_dataset_key(key: str) -> bool:
    """True when ``key`` (after stripping/lower-casing) is a pre-rename key."""
    text = key.strip().lower().replace("-", "_")
    return text in LEGACY_DATASET_KEYS or bool(_LEGACY_PERICH.match(text))


def unknown_key_hint() -> str:
    """Sentence appended to unknown-key errors."""
    return (
        "Paper names such as 'IW-J', 'CO-M', 'NLP21' or 'CO-C 1' are also accepted "
        "(case-insensitive)."
    )
