"""Words that must not appear in user-facing text (shared by the vocabulary and notebook tests).

Each rule is ``(label, compiled pattern)``. The patterns allow what is legitimate:

* dataset fixtures such as ``day0.mat`` or ``day0/sentences.mat`` (an on-disk layout);
* the name of the published CEBRA-baseline weights pack, ``nlp21-acorn-noadv``.

Besides the paper's vocabulary, ``BANNED`` holds the private account names listed in the
``ACORN_PRIVATE_NAMES`` environment variable (comma separated, empty by default), so an author can
make sure their own login name or home path never leaks into a committed file. Nothing depends on
who runs the suite: with the variable unset the rules are the same on every machine.
"""

from __future__ import annotations

import os
import re

_I = re.IGNORECASE

#: Accounts that are not private: CI runners, containers and notebook hosts.
GENERIC_USERS = frozenset({"root", "runner", "user", "ubuntu", "colab", "jovyan", "docker", "ci"})


PRIVATE_NAMES_ENV = "ACORN_PRIVATE_NAMES"


def private_user_rule(user: str) -> tuple[str, re.Pattern[str]] | None:
    """The rule for a private account name, or ``None`` when the name is empty or generic."""
    user = user.strip().lower()
    if not user or user in GENERIC_USERS:
        return None
    return ("user name", re.compile(rf"\b{re.escape(user)}\b", _I))


def private_names() -> frozenset[str]:
    """The private account names to keep out of committed files (``ACORN_PRIVATE_NAMES``)."""
    names = (name.strip().lower() for name in os.environ.get(PRIVATE_NAMES_ENV, "").split(","))
    return frozenset(name for name in names if name) - GENERIC_USERS


#: The old vocabulary for seen and unseen days, and any private account names (see above).
BANNED = [
    ("Day-0 / Day-K / day0 / dayk", re.compile(r"\bday[-_]?(?:0|k)\b(?![./]?mat\b|/)", _I)),
    ("holdout", re.compile(r"\bhold-?out\b", _I)),
    ("held-out", re.compile(r"\bheld-out\b", _I)),
    ("no-adv / noadv", re.compile(r"(?<!acorn-)\bno-?adv\b", _I)),
]
BANNED.extend(rule for name in sorted(private_names()) if (rule := private_user_rule(name)))

#: Old dataset names. Banned in prose and printed output (code may still accept them as aliases).
BANNED_IN_PROSE = [
    ("jango", re.compile(r"\bjango\b", _I)),
    ("mihili", re.compile(r"\bmihili\b", _I)),
    ("pop", re.compile(r"\bpop\b", _I)),
]


def find(text: str, rules=BANNED) -> list[tuple[int, str, str]]:
    """``(line number, rule label, offending line)`` for every banned word in ``text``."""
    hits = []
    for number, line in enumerate(text.splitlines(), start=1):
        for label, pattern in rules:
            if pattern.search(line):
                hits.append((number, label, line.strip()))
    return hits


def notebook_texts(notebook: dict):
    """Yield ``(location, kind, text)`` for the text of every cell and every textual output.

    ``kind`` is ``markdown``, ``code`` or ``output``. Images are skipped; everything else in an
    output (stream text, ``text/plain``, ``text/html``, tracebacks) is text.
    """

    def joined(value) -> str:
        return "".join(value) if isinstance(value, list) else str(value or "")

    for number, cell in enumerate(notebook.get("cells", []), start=1):
        kind = "markdown" if cell.get("cell_type") == "markdown" else "code"
        yield f"cell {number} ({kind})", kind, joined(cell.get("source"))
        for out in cell.get("outputs") or []:
            if out.get("output_type") == "stream":
                yield f"cell {number} (stream output)", "output", joined(out.get("text"))
            elif out.get("output_type") == "error":
                trace = "\n".join(out.get("traceback") or [])
                yield f"cell {number} (error output)", "output", trace
            else:
                for mime, value in (out.get("data") or {}).items():
                    if not mime.startswith("image/"):
                        yield f"cell {number} ({mime} output)", "output", joined(value)
