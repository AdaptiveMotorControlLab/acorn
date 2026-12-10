"""The demo notebooks are finished, executed and clean (structure only; nothing is run here).

A notebook that is committed must open on Colab, use only the installed ``acorn`` package, carry
its saved outputs, and show nothing that is private or in the old vocabulary. The checks are
plain functions over the parsed notebook (``_problems``), exercised on small synthetic
notebooks below and then applied to each file in ``examples/notebooks/``.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import nbformat
import pytest

from tests import vocabulary_rules as rules

_REPO = Path(__file__).resolve().parents[1]
_NOTEBOOK_DIR = _REPO / "examples" / "notebooks"

NOTEBOOKS = (
    "demo_macaque_com",
    "demo_macaque_multi",
    "demo_perich_single",
    "demo_perich_multi",
    "demo_nlp21",
    "demo_nlp21_lm",
    "demo_language_multi",
    "demo_hippocampus_single",
    "demo_hippocampus_multi",
    "demo_hippocampus_fast",
    "demo_nlp10_realtime",
)
_BEYOND_THE_MANUSCRIPT = tuple(name for name in NOTEBOOKS if "hippocampus" in name)
# The only exception to "every notebook has an Open-in-Colab badge": demo_nlp21_lm runs its language
# model in Docker images, and Colab has no Docker, so a Colab badge would send readers to a dead end.
_NO_COLAB_BADGE = ("demo_nlp21_lm",)

# Not part of the installed package: a demo may not depend on them.
_FORBIDDEN_IMPORTS = {
    "examples",
    "notebooks",
    "nb_lib",
    "tests",
}
# Cell magics whose body is Python and is therefore checked like any other cell.
_PYTHON_CELL_MAGICS = {"time", "timeit", "capture"}
_PRIVATE_PATH = re.compile(r"(?<![\w.])/(?:mnt|home|tmp)/")
_WARNING = re.compile(r"\b\w*Warning:")
_MAX_OUTPUT_LINES = 200


def _homepage() -> str:
    pyproject = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    return pyproject["project"]["urls"]["Homepage"].rstrip("/")  # https://github.com/<owner>/<repo>


# ------------------------------------------------------------------------------ checks


def _source(cell) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def _python_of(cell) -> str | None:
    """The Python a code cell runs, with IPython magics made parseable (None: not Python)."""
    source = _source(cell)
    first, _, rest = source.partition("\n")
    if first.startswith("%%"):
        if first[2:].split()[:1] and first[2:].split()[0] in _PYTHON_CELL_MAGICS:
            return rest
        return None
    try:
        from IPython.core.inputtransformer2 import TransformerManager

        return TransformerManager().transform_cell(source)
    except ImportError:  # no IPython: drop magic and shell lines instead
        return "\n".join(
            line if not line.lstrip().startswith(("%", "!")) else "pass"
            for line in source.splitlines()
        )


def _check_format(nb, name):
    try:
        nbformat.validate(nb)
    except nbformat.ValidationError as err:
        return [f"not valid nbformat {nb.get('nbformat')}: {str(err).splitlines()[0]}"]
    return [] if nb.get("nbformat") == 4 else [f"nbformat is {nb.get('nbformat')}, expected 4"]


def _check_first_cell(nb, name):
    cells = nb.get("cells", [])
    if not cells or cells[0].get("cell_type") != "markdown":
        return ["the first cell must be a markdown cell with the title and the Colab badge"]
    first = _source(cells[0])
    problems = []
    if not re.search(r"^# \S", first, re.M):
        problems.append("the first cell has no H1 title ('# Title')")
    if name in _NO_COLAB_BADGE:  # needs Docker, which Colab never has: no badge on purpose
        return problems
    if "colab.research.google.com/assets/colab-badge.svg" not in first:
        problems.append("the first cell has no 'Open in Colab' badge image")
    expected = (
        f"https://colab.research.google.com/github/{_homepage().split('github.com/')[-1]}/blob/"
    )
    urls = re.findall(r"https://colab\.research\.google\.com/github/[^\s)\"']+", first)
    good = [
        u
        for u in urls
        if u.startswith(expected) and u.endswith(f"/examples/notebooks/{name}.ipynb")
    ]
    if not good:
        found = ", ".join(urls) or "none"
        problems.append(
            f"no Colab link to {expected}<branch>/examples/notebooks/{name}.ipynb (found: {found})"
        )
    return problems


def _check_note(nb, name):
    markdown = "\n".join(_source(c) for c in nb.get("cells", []) if c["cell_type"] == "markdown")
    text = markdown.lower()
    if name in _BEYOND_THE_MANUSCRIPT:
        return (
            [] if "beyond the manuscript" in text else ["missing the 'Beyond the manuscript' label"]
        )
    if "lighter settings" in text or "beyond the manuscript" in text:
        return []
    return ["missing the 'Lighter settings than the paper' note"]


def _check_code_is_self_contained(nb, name):
    problems = []
    for number, cell in enumerate(nb.get("cells", []), start=1):
        if cell["cell_type"] != "code":
            continue
        if re.search(r"^\s*%+cd\b", _source(cell), re.M):
            problems.append(f"cell {number}: %cd changes the working directory")
        python = _python_of(cell)
        if python is None:
            continue
        try:
            tree = ast.parse(python)
        except SyntaxError as err:
            problems.append(f"cell {number}: does not parse ({err.msg}, line {err.lineno})")
            continue
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
                if node.module == "sys" and any(a.name == "path" for a in node.names):
                    problems.append(f"cell {number}: imports sys.path")
            for module in modules:
                parts = module.split(".")
                if parts[0] in _FORBIDDEN_IMPORTS:
                    problems.append(f"cell {number}: imports {module}, which is not installed")
                elif any(p.startswith("_") and not p.startswith("__") for p in parts):
                    problems.append(f"cell {number}: imports the private module {module}")
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "path"
                and isinstance(node.value, ast.Name)
                and node.value.id == "sys"
            ):
                problems.append(f"cell {number}: uses sys.path")
            if isinstance(node, ast.Attribute) and node.attr == "chdir":
                problems.append(f"cell {number}: changes the working directory (chdir)")
    return problems


def _check_executed_without_errors(nb, name):
    problems = []
    for number, cell in enumerate(nb.get("cells", []), start=1):
        if cell["cell_type"] != "code" or not _source(cell).strip():
            continue
        if cell.get("execution_count") is None:
            problems.append(f"cell {number}: has not been executed")
        for out in cell.get("outputs") or []:
            if out.get("output_type") == "error":
                problems.append(f"cell {number}: output is an error ({out.get('ename')})")
    return problems


def _outputs(nb):
    return [(w, t) for w, kind, t in rules.notebook_texts(nb) if kind == "output"]


def _check_output_is_clean(nb, name):
    problems = []
    for where, text in _outputs(nb):
        if "Traceback (most recent call last)" in text:
            problems.append(f"{where}: contains a traceback")
        if _WARNING.search(text):
            problems.append(f"{where}: contains a warning")
        if text.count("\n") > _MAX_OUTPUT_LINES:
            problems.append(f"{where}: {text.count(chr(10))} lines of output")
    return problems


def _check_no_private_paths(nb, name):
    users = rules.private_names()
    problems = []
    for where, text in _outputs(nb):
        if _PRIVATE_PATH.search(text):
            problems.append(
                f"{where}: shows an absolute path ({_PRIVATE_PATH.search(text).group(0)})"
            )
        for user in users:
            if re.search(rf"\b{re.escape(user)}\b", text, re.I):
                problems.append(f"{where}: shows the user name {user!r}")
    return problems


def _check_vocabulary(nb, name):
    problems = []
    for where, kind, text in rules.notebook_texts(nb):
        for line, label, content in rules.find(text):
            problems.append(f"{where}, line {line}: [{label}] {content[:80]}")
        if kind != "code":  # old dataset names may still be accepted as aliases in code
            for line, label, content in rules.find(text, rules.BANNED_IN_PROSE):
                problems.append(f"{where}, line {line}: [{label}] {content[:80]}")
    return problems


CHECKS = {
    "format": _check_format,
    "title and Colab badge": _check_first_cell,
    "lighter-settings note": _check_note,
    "self-contained code": _check_code_is_self_contained,
    "executed, no errors": _check_executed_without_errors,
    "clean output": _check_output_is_clean,
    "no private paths": _check_no_private_paths,
    "vocabulary": _check_vocabulary,
}


def _problems(nb, name: str) -> dict[str, list[str]]:
    found = {}
    for label, check in CHECKS.items():
        issues = check(nb, name)
        if issues:
            found[label] = issues
    return found


# ------------------------------------------------------------------ the real notebooks


def _read(name: str):
    path = _NOTEBOOK_DIR / f"{name}.ipynb"
    if not path.is_file():
        pytest.fail(f"examples/notebooks/{name}.ipynb does not exist (yet)")
    return nbformat.read(path, as_version=4)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_is_final(name):
    problems = _problems(_read(name), name)
    report = "\n".join(
        f"  {label}:\n" + "\n".join(f"    - {issue}" for issue in issues[:12])
        for label, issues in problems.items()
    )
    assert not problems, f"{name}.ipynb is not final:\n{report}"


def test_only_the_planned_demo_notebooks_exist():
    present = {path.stem for path in _NOTEBOOK_DIR.glob("*.ipynb")}
    assert present == set(NOTEBOOKS), (
        f"unexpected: {sorted(present - set(NOTEBOOKS))}; missing: {sorted(set(NOTEBOOKS) - present)}"
    )


# ------------------------------------------------------ the checks, on synthetic notebooks

_NAME = "demo_example"
_BADGE = (
    "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
    f"({_homepage().replace('https://github.com', 'https://colab.research.google.com/github')}"
    f"/blob/main/examples/notebooks/{_NAME}.ipynb)"
)


def _notebook(*cells):
    nb = nbformat.v4.new_notebook()
    nb.cells = list(cells)
    return nb


def _md(text):
    return nbformat.v4.new_markdown_cell(text)


def _code(source, outputs=(), count=1):
    cell = nbformat.v4.new_code_cell(source, execution_count=count)
    cell.outputs = list(outputs)
    return cell


def _stream(text, name="stdout"):
    return nbformat.v4.new_output("stream", name=name, text=text)


def _good(**overrides):
    cells = {
        "title": _md(f"# Demo\n\n{_BADGE}\n\n**Lighter settings than the paper.**"),
        "setup": _code("import acorn\nfrom acorn import TrainConfig"),
        "train": _code("print('R2 0.5')", [_stream("R2 0.5\n")], count=2),
    }
    cells.update(overrides)
    return _notebook(*cells.values())


def test_a_finished_notebook_passes_every_check():
    assert _problems(_good(), _NAME) == {}


def test_hippocampus_demos_must_say_beyond_the_manuscript():
    nb = _good()
    assert "Beyond the manuscript" in _check_note(nb, "demo_hippocampus_single")[0]
    nb.cells[0] = _md(f"# Beyond the manuscript: rat hippocampus\n\n{_BADGE}")
    assert _check_note(nb, "demo_hippocampus_single") == []


@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        (
            "title and Colab badge",
            {"title": _md(_BADGE.replace(_NAME, "demo_other") + "\n# Demo\nLighter settings")},
        ),
        ("lighter-settings note", {"title": _md(f"# Demo\n\n{_BADGE}")}),
        ("self-contained code", {"setup": _code("from examples import _common")}),
        ("executed, no errors", {"train": _code("x = 1", count=None)}),
        ("clean output", {"train": _code("x", [_stream("Traceback (most recent call last)\n")])}),
        ("vocabulary", {"train": _code("x", [_stream("holdout R2 0.5\n")])}),
        ("self-contained code", {"setup": _code("import sys\nsys.path.insert(0, '..')")}),
        ("self-contained code", {"setup": _code("%cd ..")}),
    ],
)
def test_each_check_catches_what_it_is_for(label, overrides):
    problems = _problems(_good(**overrides), _NAME)
    assert label in problems, problems


def test_absolute_paths_in_output_are_private_paths():
    nb = _good(train=_code("x", [_stream("saved to /tmp/alice/run\n")]))
    assert "no private paths" in _problems(nb, _NAME)


def test_listed_private_names_are_private_paths(monkeypatch):
    nb = _good(train=_code("x", [_stream("alice ran this\n")]))
    monkeypatch.delenv(rules.PRIVATE_NAMES_ENV, raising=False)
    assert "no private paths" not in _problems(nb, _NAME)  # nothing listed, nothing private
    monkeypatch.setenv(rules.PRIVATE_NAMES_ENV, "alice")
    assert "no private paths" in _problems(nb, _NAME)


def test_an_unexecuted_cell_without_source_is_not_a_problem():
    nb = _good(blank=_code("", count=None))
    assert _problems(nb, _NAME) == {}


def test_old_dataset_names_are_fine_in_code_but_not_in_prose_or_output():
    ok = _good(setup=_code("config = TrainConfig(dataset_keys=['jango'])"))
    assert _problems(ok, _NAME) == {}
    assert "vocabulary" in _problems(_good(train=_code("x", [_stream("jango\n")])), _NAME)


def test_invalid_nbformat_is_reported():
    nb = _good()
    nb.cells[2].outputs = [{"output_type": "stream", "text": "no stream name\n"}]
    assert "format" in _problems(nb, _NAME)
