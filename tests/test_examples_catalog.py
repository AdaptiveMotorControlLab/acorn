"""Every script in ``examples/`` starts, prints its usage and exits without training."""

from __future__ import annotations

import ast
import runpy
import subprocess
import sys
from pathlib import Path

import acorn
import acorn.runners

_REPO = Path(__file__).resolve().parents[1]
_EXAMPLES = _REPO / "examples"


def _scripts() -> list[Path]:
    return sorted(_EXAMPLES.glob("*.py"))


def _calls_train_model(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(
        isinstance(node, ast.Call) and getattr(node.func, "id", None) == "train_model"
        for node in ast.walk(tree)
    )


def _help_problem(script: Path, monkeypatch, capsys) -> str | None:
    """Run ``script --help`` in this process; return what is wrong with it, or None."""

    def _no_training(*_args, **_kwargs):
        raise AssertionError(f"{script.name} started training on --help")

    monkeypatch.setattr(acorn, "train_model", _no_training)
    monkeypatch.setattr(acorn.runners, "train_model", _no_training)
    monkeypatch.syspath_prepend(str(_EXAMPLES))
    monkeypatch.setattr(sys, "argv", [str(script), "--help"])
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exit_info:
        if exit_info.code not in (0, None):
            return f"--help exited with status {exit_info.code}"
    except Exception as err:
        return f"--help raised {type(err).__name__}: {err}"
    else:
        return "--help did not exit"
    help_text = capsys.readouterr().out
    if "usage:" not in help_text.lower():
        return "--help prints no usage line"
    if _calls_train_model(script):
        missing = [flag for flag in ("--output-dir", "--seed") if flag not in help_text]
        if missing:
            return f"--help does not list {', '.join(missing)}"
    return None


def test_every_script_prints_its_usage_and_exits_without_training(monkeypatch, capsys):
    scripts = _scripts()
    assert len(scripts) > 10
    problems = {}
    for script in scripts:
        problem = _help_problem(script, monkeypatch, capsys)
        if problem:
            problems[script.name] = problem
    report = "\n".join(f"  {name}: {problem}" for name, problem in problems.items())
    assert not problems, f"{len(problems)} of {len(scripts)} example scripts fail --help:\n{report}"


def test_script_runs_from_any_working_directory(tmp_path):
    script = next(p for p in _scripts() if _calls_train_model(p))
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout.lower()
