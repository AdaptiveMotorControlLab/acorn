"""The user-facing files use the paper's words, not the old internal ones.

Scans the tracked (and not yet tracked, not ignored) README, changelog, docs, example scripts
and the package's own source (the demo notebooks are scanned in ``test_demo_notebooks``). The rules are in ``tests/vocabulary_rules.py``.
Exempt: the compatibility modules (which have to name the old words to translate them), the
vendored code, and the tests themselves.
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

from tests import vocabulary_rules as rules

_REPO = Path(__file__).resolve().parents[1]
_COMPAT_MODULES = {"acorn/data/aliases.py", "acorn/utils/legacy.py"}


@lru_cache(maxsize=1)
def _repo_files() -> tuple[str, ...]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=_REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return tuple(sorted(line for line in out.splitlines() if (_REPO / line).is_file()))


def _in_area(rel: str, area: str) -> bool:
    if area == "readme":
        return rel in {"README.md", "CHANGELOG.md"}
    if area == "docs":
        return rel.startswith("docs/") and rel.endswith(".md")
    if area == "examples":
        return rel.startswith("examples/") and rel.endswith(".py")
    if area == "package":
        return (
            rel.startswith("acorn/")
            and rel.endswith(".py")
            and not rel.startswith("acorn/_vendor/")
            and rel not in _COMPAT_MODULES
        )
    raise ValueError(area)


# The demo notebooks are scanned by ``test_demo_notebooks`` (outputs and prose included).
@pytest.mark.parametrize("area", ["readme", "docs", "examples", "package"])
def test_no_lab_words_or_old_vocabulary(area):
    hits: list[str] = []
    for rel in _repo_files():
        if not _in_area(rel, area):
            continue
        text = (_REPO / rel).read_text(encoding="utf-8")
        for line, label, content in rules.find(text):
            hits.append(f"{rel}:{line}: [{label}] {content[:100]}")
    assert not hits, (
        f"{len(hits)} banned word(s) in {area} files. Use the paper's vocabulary "
        "(seen/unseen days, test set, CEBRA) and no lab names:\n" + "\n".join(hits)
    )


def test_the_rules_allow_the_legitimate_cases():
    for text in (
        "fixtures/day0.mat",
        "Datasets/day0/sentences.mat",
        "pack nlp21-acorn-noadv",
        "day00 and day10",
        "an ordinary sentence about unseen days",
    ):
        assert rules.find(text) == [], text


def test_the_rules_catch_the_banned_words():
    for text in (
        "Day-0 and Day-K",
        "day0 and dayk",
        "clean holdout R2",
        "a hold-out split",
        "the held-out trials",
        "the no-adv baseline",
        "noadv",
    ):
        assert rules.find(text), text


def test_a_private_account_name_is_caught_unless_it_is_generic():
    rule = rules.private_user_rule("alice")
    assert rules.find("notes by Alice", [rule])
    assert rules.find("a malice of crows", [rule]) == []  # whole words only
    for generic in ("root", "runner", "CI", "", "  "):
        assert rules.private_user_rule(generic) is None


def test_private_names_come_from_the_environment_not_from_the_login(monkeypatch):
    monkeypatch.delenv(rules.PRIVATE_NAMES_ENV, raising=False)
    assert rules.private_names() == frozenset()
    monkeypatch.setenv(rules.PRIVATE_NAMES_ENV, "Alice, bob ,runner,")
    assert rules.private_names() == frozenset({"alice", "bob"})


def test_old_dataset_names_are_caught_in_prose_only_by_the_prose_rules():
    assert rules.find("trained on Jango and pop", rules.BANNED_IN_PROSE)
    assert rules.find("trained on Jango and pop") == []
    assert rules.find("list.pop() and popular", rules.BANNED_IN_PROSE)
