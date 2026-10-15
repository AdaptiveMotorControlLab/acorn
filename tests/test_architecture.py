"""``acorn/`` is self-contained: it never imports from ``examples/`` or ``tests/`` and never
edits ``sys.path``. Checked on the syntax tree, so comments and strings cannot trip it.

(That training returns results in memory, and that importing the package is side-effect free,
are checked by behaviour in ``test_training_converges.py`` and ``test_import_surface.py``.)
"""

from __future__ import annotations

import ast
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_PACKAGE = _REPO / "acorn"


def _package_files() -> list[Path]:
    """Every first-party source file of the package (the vendored trees are third-party)."""
    return sorted(
        p for p in _PACKAGE.rglob("*.py") if "_vendor" not in p.relative_to(_PACKAGE).parts
    )


def _where(path: Path, node: ast.AST) -> str:
    return f"{path.relative_to(_REPO).as_posix()}:{node.lineno}"


def _imported_modules(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node, node.module


def test_package_does_not_import_examples_or_tests():
    outside = {"examples", "tests"}
    hits = [
        f"{_where(path, node)}: import {module}"
        for path in _package_files()
        for node, module in _imported_modules(ast.parse(path.read_text(encoding="utf-8")))
        if module.split(".")[0] in outside
    ]
    assert not hits, "acorn/ must not depend on code outside the package:\n" + "\n".join(hits)


def _edits_sys_path(node: ast.AST) -> bool:
    def is_sys_path(expr: ast.AST) -> bool:
        return (
            isinstance(expr, ast.Attribute)
            and expr.attr == "path"
            and isinstance(expr.value, ast.Name)
            and expr.value.id == "sys"
        )

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return is_sys_path(node.func.value) and node.func.attr in {"insert", "append", "extend"}
    if isinstance(node, (ast.Assign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return any(is_sys_path(target) for target in targets)
    return False


def test_package_does_not_edit_sys_path():
    hits = [
        _where(path, node)
        for path in _package_files()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if _edits_sys_path(node)
    ]
    assert not hits, "acorn/ must not edit sys.path:\n" + "\n".join(hits)
