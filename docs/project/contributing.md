# Contributing

Contributions are welcome: bug reports, documentation fixes, new datasets and new recipes. Open an issue first for anything larger than a small fix.

## Development setup

```bash
git clone https://github.com/AdaptiveMotorControlLab/acorn.git
cd acorn
uv venv --python 3.12
uv pip install -e ".[dev]"
pre-commit install
```

Run the checks before you open a pull request:

```bash
pytest -q                        # needs no datasets and no GPU
ruff check acorn tests examples
ruff format --check acorn tests examples
mypy acorn
```

`pre-commit` runs Ruff (lint and format) on each commit. Use `CUDA_VISIBLE_DEVICES=""` to keep tests off a shared GPU.

## Building these docs

```bash
uv pip install -e ".[docs]"
python -m sphinx -W -b html docs docs/_build/html
```

`-W` turns warnings into errors, which is how CI builds the docs. The build copies the notebooks from `examples/notebooks/` into `docs/demos/notebooks/` (git-ignored) and does not execute them: the pages show the outputs stored in the notebooks.

## Where things live

| Folder | Content |
|---|---|
| `acorn/` | The installable package; everything it needs lives here |
| `examples/` | One script per paper experiment and the demo notebooks; they use only the public API |
| `tests/` | The test suite |
| `docs/` | This site (Sphinx, MyST, pydata-sphinx-theme, sphinx-design) |

How to extend ACORN: [Bring your own data](../guides/bring-your-own-data.md) and [Customize the model](../guides/customize-the-model.md).
