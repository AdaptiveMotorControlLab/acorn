# Contributing

Clone with GitHub access (the repository is private). Then:

```bash
uv pip install -e ".[dev]"
pre-commit install
pytest -q
ruff check acorn tests examples
ruff format --check acorn tests examples
mypy acorn
```

`pre-commit install` runs Ruff (lint + Black-compatible format) pre-commit.
`pytest -q` runs the same Ruff checks, so a local test run matches CI
lint. It needs no datasets and no GPU.
Run `mypy acorn` as well.

To build HTML locally:

```bash
uv pip install -e ".[docs]"
sphinx-build -W -b html docs docs/_build/html
```

The `[docs]` extra is for maintainers and CI. It is not part of `.[dev]`.
HTML stays local while this repository is private.

Next: [Get started](../start/index.md)
